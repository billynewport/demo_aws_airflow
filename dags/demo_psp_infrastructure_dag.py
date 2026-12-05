"""
Infrastructure DAG for Demo_PSP Data Platform
Generated automatically by DataSurface Yellow Airflow 3.x Platform

This DAG contains the core infrastructure tasks:
- MERGE task: Generates infrastructure terraform files
- Reconcile views task: Reconciles workspace views
- Metrics collector task: Collects and processes metrics
- Apply security task: Applies security configurations
- Table removal task: Cleans up unused tables

Airflow 3.x Changes:
- Operators moved to airflow.providers.standard package
- provide_context parameter removed (always provided)
- Variable access replaced with XCom for task communication
- State import updated to TaskInstanceState
"""

from datetime import datetime, timedelta, timezone
from airflow import DAG
from airflow.sdk import Asset, Param, Variable
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
# do_xcom_push=True attaches an XCom sidecar container to each KPO pod. Airflow's default sidecar
# image is bare "alpine", i.e. alpine:latest — and Kubernetes defaults a :latest tag's
# imagePullPolicy to Always. That does NOT re-download the (cached) layers, but it forces the kubelet
# to make a Docker Hub manifest round-trip on EVERY pod start ("is :latest still this digest?").
# Intermittent Docker Hub unreachability on that check fails the pod with ImagePullBackOff. Pin the
# sidecar to a specific alpine version and force IfNotPresent, so each node pulls it once and then
# serves it from cache with no further Docker Hub contact. Alpine (busybox) is required: Airflow
# terminates the sidecar with `kill -2 $(pgrep -f sh)`, and the DataSurface image (python:slim) has
# no pgrep (procps), which left the sidecar running forever and hung one-shot DT/file-feed KPO pods.
# NOTE: this mutates Airflow's PROCESS-GLOBAL PodDefaults.SIDECAR_CONTAINER at DAG-parse time, so it
# is only safe under the invariant that a given Airflow instance hosts exactly ONE Yellow PSP (one
# airflowName per PSP) — enforced elsewhere. If multi-PSP-per-Airflow is ever allowed, the last DAG
# parsed would win the global; the override would then have to move off PodDefaults (cncf-kubernetes
# provider 10.13.0 has no per-operator sidecar-image parameter).
from airflow.providers.cncf.kubernetes.utils.xcom_sidecar import PodDefaults as _XComSidecarDefaults
_XComSidecarDefaults.SIDECAR_CONTAINER.image = 'alpine:3.24'
_XComSidecarDefaults.SIDECAR_CONTAINER.image_pull_policy = 'IfNotPresent'
# Airflow 3.x: Standard operators moved to airflow.providers.standard package
from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.providers.standard.operators.python import PythonOperator, BranchPythonOperator, ShortCircuitOperator
from airflow.providers.standard.sensors.python import PythonSensor
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
import json
import os
import logging
import base64
import hashlib
import re
import shlex
import urllib.request
import urllib.error
from urllib.parse import quote
from kubernetes import client, config
from kubernetes.client import models as k8s
# Non-root by default (1.40.3): every DataSurface job pod runs as the PSP's podRunAsUser/
# podRunAsGroup (default 1000:1000) and
# the cache PVCs are owned 1000:1000 by the cache-permissions migration Job. fsGroup is also
# set but is a no-op on Longhorn RWX/NFS, so ownership is what grants access.
DATASURFACE_RUN_AS_USER = 1000
DATASURFACE_RUN_AS_GROUP = 1000
DATASURFACE_FS_GROUP = 1000
DATASURFACE_POD_SECURITY_CONTEXT = k8s.V1PodSecurityContext(
    run_as_user=DATASURFACE_RUN_AS_USER,
    run_as_group=DATASURFACE_RUN_AS_GROUP,
    run_as_non_root=True,
    fs_group=DATASURFACE_FS_GROUP,
    seccomp_profile=k8s.V1SeccompProfile(type='RuntimeDefault'),
)
# PodSecurity "restricted" for every container (#782): no privilege escalation, no capabilities.
DATASURFACE_CONTAINER_SECURITY_CONTEXT = k8s.V1SecurityContext(
    allow_privilege_escalation=False,
    run_as_non_root=True,
    capabilities=k8s.V1Capabilities(drop=['ALL']),
)
# Containers that execute repository Python (eco.py / commands.py). The image root
# is read-only, so that code cannot plant a module beside the credential-bearing
# parent (0925-SAFE-LOADER-FS-ISOLATION). Writable paths are an emptyDir at /tmp
# (also HOME) and the git checkout: the cache PVC when it is enabled, otherwise
# an emptyDir. Ingestion and transformer containers keep the general context.
DATASURFACE_SAFE_LOADER_CONTAINER_SECURITY_CONTEXT = k8s.V1SecurityContext(
    allow_privilege_escalation=False,
    run_as_non_root=True,
    run_as_user=DATASURFACE_RUN_AS_USER,
    run_as_group=DATASURFACE_RUN_AS_GROUP,
    read_only_root_filesystem=True,
    capabilities=k8s.V1Capabilities(drop=['ALL']),
)
# The XCom sidecar (alpine) is restricted too; it runs as the pod uid like every container.
_XComSidecarDefaults.SIDECAR_CONTAINER.security_context = DATASURFACE_CONTAINER_SECURITY_CONTEXT


def safe_loader_scratch(volume_prefix: str) -> tuple[list, list]:
    """emptyDir mounts a safe-loader container can write on a read-only root."""
    volumes: list = [
        k8s.V1Volume(
            name=volume_prefix + '-tmp',
            empty_dir=k8s.V1EmptyDirVolumeSource(),
        ),
    ]
    mounts: list = [
        k8s.V1VolumeMount(name=volume_prefix + '-tmp', mount_path='/tmp', read_only=False),
    ]

    return volumes, mounts


def _with_safe_loader_home(env_vars: list) -> list:
    """Point HOME at the writable /tmp emptyDir. The image HOME is on the root."""
    copied = list(env_vars)
    if not any(getattr(item, 'name', None) == 'HOME' for item in copied):
        copied.append(k8s.V1EnvVar(name='HOME', value='/tmp'))
    return copied
DATASURFACE_IMAGE_PULL_SECRETS = [
    k8s.V1LocalObjectReference(name='datasurface-registry')
]
# Airflow's KubernetesPodOperator defaults to a 120-second pod-start deadline. A
# cold pull of the release image can legitimately consume most of that budget,
# leaving too little time for init containers. Keep this distinct from the task
# execution timeout: it only governs how long Kubernetes may take to start the pod.
POD_STARTUP_TIMEOUT_SECONDS = 600
from typing import Optional, Union, TypedDict, NotRequired, List, Dict, Any
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from abc import ABC, abstractmethod
from typing import Tuple

# #776: the kubelet creates a missing subPath directory itself, as root, with the PVC root's
# mode. With the root at 2750 uid:gid that directory is root:gid 2750 and the pod uid can't write
# it; on a fresh RWX volume it is root 0777. So every pod that mounts a subPath of a cache PVC
# first runs this tiny unprivileged init container (pod uid:gid, restricted): it mounts the whole
# PVC, creates the missing subPath directories with 2750, and resets the PVC root to 2750 if it
# owns it. It never changes the mode of a directory it did not create.
# It only warns, never fails: an entry it can't change is reported and left as it is. It is a
# fixed platform script from the datasurface image with no env, credentials or repository code,
# the one sanctioned unscoped git-cache mount in a DAG pod (0925-GIT-CACHE-RW-MOUNTS).
CACHE_SUBPATH_INIT_NAME = 'cache-subpath-init'
CACHE_SUBPATH_INIT_ROOT = '/cache-subpath-init'

CACHE_SUBPATH_INIT_CLAIMS = frozenset({
    'git-cache-pvc',
    'git-cache-pvc-compiled-models',
})

CACHE_SUBPATH_INIT_SCRIPT = r'''set -eu
set -f
root="$1"; shift
me="$(id -u)"
warn() { echo "cache-subpath-init: WARNING: $*"; }
describe() { ls -ldn "$1" | awk '{print $1 " " $3 ":" $4}'; }
owned() { [ -n "$(find "$1" -prune -user "$me" 2>/dev/null)" ]; }
fix() {
  if owned "$1"; then
    chmod 2750 "$1" || warn "could not chmod $1"
  else
    warn "$1 ($(describe "$1")) is not owned by uid $me; left as it is"
  fi
}
# The PVC root is reset where we own it; subPath directories get 2750 only when we create them.
fix "$root"
for sub in "$@"; do
  case "/$sub/" in
    //*|*/../*|*/./*) warn "refusing subPath '$sub'"; continue ;;
  esac
  path="$root"
  IFS=/
  for part in $sub; do
    [ -n "$part" ] || continue
    path="$path/$part"
    if [ ! -e "$path" ] && [ ! -L "$path" ]; then
      if mkdir "$path" 2>/dev/null; then
        # chmod has no -h: never follow a symlink swapped in since mkdir.
        [ -L "$path" ] || chmod 2750 "$path" || warn "could not chmod $path"
        continue
      fi
      [ -d "$path" ] || { warn "cannot create $path"; break; }
    fi
    if [ -L "$path" ] || [ ! -d "$path" ]; then
      warn "$path is not a directory; left as it is"; break
    fi
    if ! owned "$path" && [ ! -w "$path" ]; then
      warn "$path ($(describe "$path")) is not writable by uid $me; left as it is"
    fi
  done
  unset IFS
done
exit 0
'''


def cache_subpath_init_containers(volumes, volume_mounts) -> list:
    """The cache-subpath-init containers for a pod: one per cache PVC volume it subPath-mounts.

    The single generator for #776. Callers pass the pod's volumes and every container's mounts;
    a pod that mounts no cache PVC through a subPath gets none.
    """
    claims = {}
    for volume in volumes or []:
        pvc = getattr(volume, 'persistent_volume_claim', None)
        if pvc is not None:
            claims[volume.name] = pvc.claim_name
    sub_paths: Dict[str, List[str]] = {}
    for mount in volume_mounts or []:
        sub_path = getattr(mount, 'sub_path', None)
        if sub_path and claims.get(mount.name) in CACHE_SUBPATH_INIT_CLAIMS:
            paths = sub_paths.setdefault(mount.name, [])
            if sub_path not in paths:
                paths.append(sub_path)
    containers = []
    for index, (volume_name, paths) in enumerate(sub_paths.items()):
        containers.append(k8s.V1Container(
            name=CACHE_SUBPATH_INIT_NAME if index == 0 else f'{CACHE_SUBPATH_INIT_NAME}-{index}',
            image='registry.gitlab.com/datasurface-inc/datasurface/datasurface:v1.56.2',
            image_pull_policy='IfNotPresent',
            security_context=DATASURFACE_CONTAINER_SECURITY_CONTEXT,
            resources=k8s.V1ResourceRequirements(requests={'cpu': '10m', 'memory': '16Mi'}),
            command=['/bin/sh', '-c', CACHE_SUBPATH_INIT_SCRIPT, CACHE_SUBPATH_INIT_NAME],
            args=[CACHE_SUBPATH_INIT_ROOT, *paths],
            volume_mounts=[k8s.V1VolumeMount(
                name=volume_name, mount_path=CACHE_SUBPATH_INIT_ROOT, read_only=False)],
        ))
    return containers
try:
    from airflow.sdk.definitions.context import get_parsing_context
except ImportError:
    from airflow.utils.dag_parsing_context import get_parsing_context

# Airflow 3.x: Use standard Python logging instead of task_instance.log
_logger = logging.getLogger(__name__)

# Module-level flag to suppress verbose logging during task execution
# Set based on parsing context at module load time
_silent_mode = False

# Sharding configuration for parallel DAG file processing
# When num_shards > 1, each DAG file only loads DAGs where dag_hash % num_shards == shard_number
_num_shards = 1
_shard_number = 0
# Shards partition the dynamic DAG catalogue, but merge/commands/freshness are
# PSP-wide control-plane work.  Shard 0 is the stable single owner; every other
# infrastructure DAG keeps the task ids as inert nodes so the dependency graph
# remains identical without racing the same platform operation.
_is_control_plane_owner = _shard_number == 0

# Provider connection policy rendered from the model. Runtime ingestion jobs
# load the model and use db_utils.createEngine directly; the Airflow control
# plane must carry the same connect_args into its pre-model bootstrap engines.
MERGE_DB_CONNECT_ARGS: Dict[str, Any] = json.loads(
    r'''{}'''
)
CONTROL_COL_DAG_ID = '"dag_id"'
CONTROL_COL_DAG_HASH = '"dag_hash"'
CONTROL_COL_CONFIG_JSON = '"config_json"'
CONTROL_COL_STATUS = '"status"'

# Airflow schedules queued tasks by priority_weight when pool/executor slots free up.
# Keep system/factory control-plane DAGs ahead of high-volume data-plane DAGs.
SYSTEM_DAG_PRIORITY_WEIGHT = 2_147_483_647
SYSTEM_DAG_WEIGHT_RULE = 'absolute'
LOCK_POD_SERVICE_ACCOUNT = 'demo-psp-lock-pod-sa'


def _get_shard_filter() -> str:
    """Return SQL WHERE clause fragment for shard filtering, or empty string if not sharded."""
    if _num_shards > 1:
        return f" AND {CONTROL_COL_DAG_HASH} % {_num_shards} = {_shard_number}"
    return ""


class SecretManager(ABC):
    @abstractmethod
    def getUserPassword(self, credential_name: str) -> Tuple[Union[k8s.V1EnvVarSource, str], Union[k8s.V1EnvVarSource, str]]:
        """Return Kubernetes EnvVarSource objects for USER and PASSWORD for a credential"""
        pass

    @abstractmethod
    def getApiKey(self, credential_name: str) -> Tuple[Union[k8s.V1EnvVarSource, str], Union[k8s.V1EnvVarSource, str]]:
        """Return Kubernetes EnvVarSource objects for API key and secret"""
        pass

    @abstractmethod
    def getPATSecret(self, credential_name: str) -> Union[k8s.V1EnvVarSource, str]:
        """Return a Kubernetes EnvVarSource for a personal access token"""
        pass

    @abstractmethod
    def getCaCertBundle(self, credential_name: str) -> Union[k8s.V1EnvVarSource, str]:
        """Return env-var source (or string) for the CA bundle.
        Reads from the secret store under the key 'CA_CERT'."""
        ...

    def getPrivateKeyAuthTlsMaterial(self, credential_name: str) -> Tuple[Optional[str], Optional[str]]:
        """Return the optional (CLIENT_CERT, CA_CERT) PEM stored with a PRIVATE_KEY_AUTH
        credential. PostgreSQL key-pair login needs them; a backend that cannot hold them
        returns (None, None)."""
        return None, None

    def getCredential(self, credential_name: str, credential_type: str) -> List[k8s.V1EnvVar]:
        """Return env vars needed to expose the named credential of the given type
        to a job pod. Dispatches per credential_type, calling the per-type getters
        and shaping their returns into env vars."""
        if credential_type == 'USER_PASSWORD':
            user, password = self.getUserPassword(credential_name)
            return [
                SecretManager.to_envvar(f"{credential_name}_USER", user),
                SecretManager.to_envvar(f"{credential_name}_PASSWORD", password),
                k8s.V1EnvVar(name=f"{credential_name}_TYPE", value='USER_PASSWORD'),
            ]
        if credential_type == 'API_KEY_PAIR':
            api_key, api_secret = self.getApiKey(credential_name)
            return [
                SecretManager.to_envvar(f"{credential_name}_API_KEY", api_key),
                SecretManager.to_envvar(f"{credential_name}_API_SECRET", api_secret),
                k8s.V1EnvVar(name=f"{credential_name}_TYPE", value='API_KEY_PAIR'),
            ]
        if credential_type == 'API_TOKEN':
            token = self.getPATSecret(credential_name)
            return [
                SecretManager.to_envvar(f"{credential_name}_TOKEN", token),
                k8s.V1EnvVar(name=f"{credential_name}_TYPE", value='API_TOKEN'),
            ]
        if credential_type == 'PRIVATE_KEY_AUTH':
            user, private_key, passphrase = self.getPrivateKeyAuth(credential_name)
            return [
                SecretManager.to_envvar(f"{credential_name}_USER", user),
                SecretManager.to_envvar(f"{credential_name}_PRIVATE_KEY", private_key),
                SecretManager.to_envvar(f"{credential_name}_PASSPHRASE", passphrase),
                k8s.V1EnvVar(name=f"{credential_name}_TYPE", value='PRIVATE_KEY_AUTH'),
            ]
        if credential_type == 'MTLS_CERT_WITH_KEY':
            public_cert, private_key, passphrase = self.getMtlsCertWithKey(credential_name)
            return [
                SecretManager.to_envvar(f"{credential_name}_PUBLIC_CERT", public_cert),
                SecretManager.to_envvar(f"{credential_name}_PRIVATE_KEY", private_key),
                SecretManager.to_envvar(f"{credential_name}_PASSPHRASE", passphrase),
                k8s.V1EnvVar(name=f"{credential_name}_TYPE", value='MTLS_CERT_WITH_KEY'),
            ]
        if credential_type == 'CA_CERT_BUNDLE':
            ca_cert = self.getCaCertBundle(credential_name)
            return [
                SecretManager.to_envvar(f"{credential_name}_CA_CERT", ca_cert),
                k8s.V1EnvVar(name=f"{credential_name}_TYPE", value='CA_CERT_BUNDLE'),
            ]
        if credential_type == 'PUBLIC_KEY':
            public_key = self._secret_key_env_source(credential_name, 'PUBLIC_KEY')
            return [
                SecretManager.to_envvar(f"{credential_name}_PUBLIC_KEY", public_key),
                k8s.V1EnvVar(name=f"{credential_name}_TYPE", value='PUBLIC_KEY'),
            ]
        if credential_type == 'PRIVATE_KEY':
            private_key = self._secret_key_env_source(credential_name, 'PRIVATE_KEY')
            return [
                SecretManager.to_envvar(f"{credential_name}_PRIVATE_KEY", private_key),
                k8s.V1EnvVar(name=f"{credential_name}_TYPE", value='PRIVATE_KEY'),
            ]
        if credential_type == 'OPENPGP_PRIVATE_KEY':
            private_key = self._secret_key_env_source(credential_name, 'PRIVATE_KEY')
            passphrase = self._secret_key_env_source(credential_name, 'PASSPHRASE', optional=True)
            return [
                SecretManager.to_envvar(f"{credential_name}_PRIVATE_KEY", private_key),
                SecretManager.to_envvar(f"{credential_name}_PASSPHRASE", passphrase),
                k8s.V1EnvVar(name=f"{credential_name}_TYPE", value='OPENPGP_PRIVATE_KEY'),
            ]
        if credential_type == 'OPENPGP_PUBLIC_KEY':
            public_key = self._secret_key_env_source(credential_name, 'PUBLIC_KEY')
            return [
                SecretManager.to_envvar(f"{credential_name}_PUBLIC_KEY", public_key),
                k8s.V1EnvVar(name=f"{credential_name}_TYPE", value='OPENPGP_PUBLIC_KEY'),
            ]
        raise ValueError(f"Unsupported credential type '{credential_type}' for credential '{credential_name}'")

    @staticmethod
    def to_envvar(name: str, val: Union[str, k8s.V1EnvVarSource]) -> k8s.V1EnvVar:
        return k8s.V1EnvVar(name=name, value=val) if isinstance(val, str) else k8s.V1EnvVar(name=name, value_from=val)

# Airflow 3.x Kubernetes Secret Manager
# This version reads secrets directly from the Kubernetes API,
# which is necessary because Airflow 3.x's SDK task runner runs in a subprocess
# that doesn't inherit environment variables from the pod.
#
# RBAC permissions required:
# - The Airflow service account must have 'get' permission on secrets in the namespace

import base64
import hashlib
from typing import Dict, List, Optional, Tuple, Union
from kubernetes import client, config
from kubernetes.client import models as k8s


class K8sSecretManager(SecretManager):
    """
    Kubernetes Secret Manager that reads secrets directly from the Kubernetes API.
    
    This allows DAG code running inside Airflow (scheduler, workers) to access
    the namespace-local Kubernetes Secrets created directly or by ESO.
    
    The Airflow service account must have RBAC permissions to read secrets in the namespace.
    """
    
    def __init__(self, namespace: str):
        super().__init__()
        self.namespace = namespace
        self._api: Optional[client.CoreV1Api] = None
    
    @property
    def api(self) -> client.CoreV1Api:
        """Lazily initialize the Kubernetes API client."""
        if self._api is None:
            try:
                # Try in-cluster config first (when running inside Kubernetes)
                config.load_incluster_config()
            except config.ConfigException:
                # Fall back to kubeconfig for local development
                config.load_kube_config()
            self._api = client.CoreV1Api()
        return self._api
    
    def _normalize_secret_name(self, name: str) -> str:
        """Normalize credential name to valid K8s secret name (RFC 1123).

        Must match ``datasurface.platforms.yellow.external_secrets.to_k8s_name``
        (and therefore ``K8sUtils.to_k8s_name``) exactly — including the
        digest-derived ``ds-<sha256[:12]>`` fallback for names that normalize
        to empty (e.g. ``"_"``, non-ASCII-only). Keep this body in lockstep
        with that function; ``test_k8s_secret_name_matches_to_k8s_name`` is the
        differential tripwire.
        """
        import re
        original = name
        name = name.lower().replace('_', '-').replace(' ', '-')
        name = re.sub(r'[^a-z0-9-]', '', name)
        name = re.sub(r'-+', '-', name)
        name = name.strip('-')
        if not name and original:
            # Width must match external_secrets._OWNERSHIP_DIGEST_LEN (12).
            return f"ds-{hashlib.sha256(original.encode('utf-8')).hexdigest()[:12]}"
        return name
    
    def _read_secret_object(self, secret_name: str) -> k8s.V1Secret:
        """Read a secret from Kubernetes."""
        # Normalize the secret name for K8s (underscores not allowed)
        k8s_secret_name = self._normalize_secret_name(secret_name)
        try:
            return self.api.read_namespaced_secret(name=k8s_secret_name, namespace=self.namespace)
        except client.ApiException as e:
            if e.status == 404:
                raise Exception(f"Secret '{secret_name}' not found in namespace '{self.namespace}'")
            raise Exception(f"Failed to read secret '{secret_name}': {e.reason}")

    def _read_secret(self, secret_name: str) -> Dict[str, str]:
        """Read a secret from Kubernetes and return decoded data."""
        secret = self._read_secret_object(secret_name)
        if secret.data is None:
            return {}
        # Decode base64-encoded secret data
        return {k: base64.b64decode(v).decode('utf-8') for k, v in secret.data.items()}

    def _secret_key_env_source(
        self,
        credential_name: str,
        key: str,
        optional: bool = False,
    ) -> Union[k8s.V1EnvVarSource, str]:
        """Return an EnvVarSource pointing at the documented secret key.

        Do not read Kubernetes during DAG construction. Missing secrets or
        missing required keys should fail only the affected job pod at runtime,
        not dynamic DAG discovery for the rest of the system.
        """
        if not key:
            if optional:
                return ""
            raise Exception(f"Credential '{credential_name}' missing required secret key name")
        return k8s.V1EnvVarSource(
            secret_key_ref=k8s.V1SecretKeySelector(
                name=self._normalize_secret_name(credential_name),
                key=key,
                optional=optional,
            )
        )

    def _credential_env_var(
        self,
        credential_name: str,
        suffix: str,
        key: str,
        optional: bool = False,
    ) -> k8s.V1EnvVar:
        # Normalize once so env-var prefixes match KubernetesEnvVarsCredentialStore
        # (to_k8s_name) even if a caller still passes a raw model credential name.
        credential_name = self._normalize_secret_name(credential_name)
        source = self._secret_key_env_source(credential_name, key, optional=optional)
        return SecretManager.to_envvar(f"{credential_name}_{suffix}", source)

    def getCredential(self, credential_name: str, credential_type: str) -> List[k8s.V1EnvVar]:
        """Return env vars that reference Kubernetes Secrets instead of copying values.

        The inherited implementation is still appropriate for external vault
        backends, where Kubernetes cannot natively dereference the provider.
        For the Kubernetes backend, use secretKeyRef so users with pod-read
        access see only secret references, not plaintext credentials.
        """
        credential_name = self._normalize_secret_name(credential_name)
        if credential_type == 'USER_PASSWORD':
            return [
                self._credential_env_var(credential_name, 'USER', 'USER'),
                self._credential_env_var(credential_name, 'PASSWORD', 'PASSWORD'),
                k8s.V1EnvVar(name=f"{credential_name}_TYPE", value='USER_PASSWORD'),
            ]
        if credential_type == 'API_KEY_PAIR':
            return [
                self._credential_env_var(credential_name, 'API_KEY', 'API_KEY'),
                self._credential_env_var(credential_name, 'API_SECRET', 'API_SECRET'),
                # AWS STS temporary keys carry a session token. Optional: a secret without the
                # key still starts the pod and behaves exactly as before.
                self._credential_env_var(credential_name, 'SESSION_TOKEN', 'SESSION_TOKEN', optional=True),
                k8s.V1EnvVar(name=f"{credential_name}_TYPE", value='API_KEY_PAIR'),
            ]
        if credential_type == 'API_TOKEN':
            return [
                self._credential_env_var(credential_name, 'TOKEN', 'TOKEN'),
                k8s.V1EnvVar(name=f"{credential_name}_TYPE", value='API_TOKEN'),
            ]
        if credential_type == 'PRIVATE_KEY_AUTH':
            return [
                self._credential_env_var(credential_name, 'USER', 'USER'),
                self._credential_env_var(credential_name, 'PRIVATE_KEY', 'PRIVATE_KEY'),
                self._credential_env_var(
                    credential_name,
                    'PASSPHRASE',
                    'PASSPHRASE',
                    optional=True,
                ),
                # PostgreSQL key-pair is TLS client-certificate auth and also needs the client
                # certificate and the server CA. Optional: Snowflake key-pair secrets omit them.
                self._credential_env_var(credential_name, 'CLIENT_CERT', 'CLIENT_CERT', optional=True),
                self._credential_env_var(credential_name, 'CA_CERT', 'CA_CERT', optional=True),
                k8s.V1EnvVar(name=f"{credential_name}_TYPE", value='PRIVATE_KEY_AUTH'),
            ]
        if credential_type == 'MTLS_CERT_WITH_KEY':
            return [
                self._credential_env_var(credential_name, 'PUBLIC_CERT', 'PUBLIC_CERT'),
                self._credential_env_var(credential_name, 'PRIVATE_KEY', 'PRIVATE_KEY'),
                self._credential_env_var(
                    credential_name,
                    'PASSPHRASE',
                    'PASSPHRASE',
                    optional=True,
                ),
                k8s.V1EnvVar(name=f"{credential_name}_TYPE", value='MTLS_CERT_WITH_KEY'),
            ]
        if credential_type == 'CA_CERT_BUNDLE':
            return [
                self._credential_env_var(credential_name, 'CA_CERT', 'CA_CERT'),
                k8s.V1EnvVar(name=f"{credential_name}_TYPE", value='CA_CERT_BUNDLE'),
            ]
        if credential_type == 'PUBLIC_KEY':
            return [
                self._credential_env_var(credential_name, 'PUBLIC_KEY', 'PUBLIC_KEY'),
                k8s.V1EnvVar(name=f"{credential_name}_TYPE", value='PUBLIC_KEY'),
            ]
        if credential_type == 'PRIVATE_KEY':
            return [
                self._credential_env_var(credential_name, 'PRIVATE_KEY', 'PRIVATE_KEY'),
                k8s.V1EnvVar(name=f"{credential_name}_TYPE", value='PRIVATE_KEY'),
            ]
        if credential_type == 'OPENPGP_PRIVATE_KEY':
            return [
                self._credential_env_var(credential_name, 'PRIVATE_KEY', 'PRIVATE_KEY'),
                self._credential_env_var(
                    credential_name,
                    'PASSPHRASE',
                    'PASSPHRASE',
                    optional=True,
                ),
                k8s.V1EnvVar(name=f"{credential_name}_TYPE", value='OPENPGP_PRIVATE_KEY'),
            ]
        if credential_type == 'OPENPGP_PUBLIC_KEY':
            return [
                self._credential_env_var(credential_name, 'PUBLIC_KEY', 'PUBLIC_KEY'),
                k8s.V1EnvVar(name=f"{credential_name}_TYPE", value='OPENPGP_PUBLIC_KEY'),
            ]
        raise ValueError(f"Unsupported credential type '{credential_type}' for credential '{credential_name}'")

    def getUserPassword(self, credential_name: str) -> Tuple[str, str]:
        """
        Read USER and PASSWORD from a Kubernetes secret.

        Expected secret format:
        - Key: USER -> value: username
        - Key: PASSWORD -> value: password
        """
        secret_data = self._read_secret(credential_name)
        user: str = secret_data.get('USER', '')
        password: str = secret_data.get('PASSWORD', '')

        if not user or not password:
            raise Exception(f"Secret '{credential_name}' missing required keys: USER, PASSWORD")

        return user, password

    def getPATSecret(self, credential_name: str) -> str:
        """
        Read a Personal Access Token from a Kubernetes secret.

        Expected secret format:
        - Key: TOKEN -> value: the PAT
        """
        secret_data = self._read_secret(credential_name)
        token: str = secret_data.get('TOKEN', '')

        if not token:
            raise Exception(f"Secret '{credential_name}' missing required key: TOKEN")

        return token

    def getApiKey(self, credential_name: str) -> Tuple[str, str]:
        """
        Read API key and secret from a Kubernetes secret.

        Expected secret format:
        - Key: API_KEY -> value: the API key
        - Key: API_SECRET -> value: the API secret
        """
        secret_data = self._read_secret(credential_name)
        api_key: str = secret_data.get('API_KEY', '')
        api_secret: str = secret_data.get('API_SECRET', '')

        if not api_key or not api_secret:
            raise Exception(f"Secret '{credential_name}' missing required keys: API_KEY, API_SECRET")

        return api_key, api_secret

    def getPrivateKeyAuth(self, credential_name: str) -> Tuple[str, str, str]:
        """
        Read username, private key, and passphrase from a Kubernetes secret.
        Used for key-pair authentication (e.g., Snowflake).

        Expected secret format:
        - Key: USER -> value: username
        - Key: PRIVATE_KEY -> value: PEM-encoded private key content
        - Key: PASSPHRASE -> value: passphrase for encrypted private key (can be empty)
        """
        secret_data = self._read_secret(credential_name)
        user: str = secret_data.get('USER', '')
        private_key: str = secret_data.get('PRIVATE_KEY', '')
        passphrase: str = secret_data.get('PASSPHRASE', '')

        if not user or not private_key:
            raise Exception(f"Secret '{credential_name}' missing required keys: USER, PRIVATE_KEY")

        return user, private_key, passphrase

    def getPrivateKeyAuthTlsMaterial(self, credential_name: str) -> Tuple[Optional[str], Optional[str]]:
        """
        Read the optional PostgreSQL TLS material stored with a key-pair credential.

        PostgreSQL key-pair login is TLS client-certificate authentication, so an
        in-process PostgreSQL engine also needs the client certificate and the CA that
        verifies the server. Snowflake key-pair secrets have neither.

        Optional secret keys:
        - Key: CLIENT_CERT -> value: PEM-encoded client certificate
        - Key: CA_CERT -> value: PEM-encoded CA certificate(s) that verify the server

        Returns (client_cert, ca_cert); an absent or empty key is None.
        """
        secret_data = self._read_secret(credential_name)
        return secret_data.get('CLIENT_CERT') or None, secret_data.get('CA_CERT') or None

    def getMtlsCertWithKey(self, credential_name: str) -> Tuple[str, str, str]:
        """
        Read public certificate, private key, and passphrase from a Kubernetes secret.
        Used for mutual TLS (mTLS) authentication.

        Expected secret format:
        - Key: PUBLIC_CERT -> value: PEM-encoded public certificate content
        - Key: PRIVATE_KEY -> value: PEM-encoded private key content
        - Key: PASSPHRASE -> value: passphrase for encrypted private key (can be empty)
        """
        secret_data = self._read_secret(credential_name)
        public_cert: str = secret_data.get('PUBLIC_CERT', '')
        private_key: str = secret_data.get('PRIVATE_KEY', '')
        passphrase: str = secret_data.get('PASSPHRASE', '')

        if not public_cert or not private_key:
            raise Exception(f"Secret '{credential_name}' missing required keys: PUBLIC_CERT, PRIVATE_KEY")

        return public_cert, private_key, passphrase

    def getCaCertBundle(self, credential_name: str) -> str:
        """
        Read a CA certificate bundle from a Kubernetes secret.

        Expected secret format:
        - Key: CA_CERT -> value: PEM-encoded CA bundle content
        """
        secret_data = self._read_secret(credential_name)
        ca_cert: str = secret_data.get('CA_CERT', '')

        if not ca_cert:
            raise Exception(f"Secret '{credential_name}' missing required key: CA_CERT")

        return ca_cert

secret_manager = K8sSecretManager(namespace='demo1-aws')

def build_otlp_env_vars(config: Dict, default_port: int = 4318) -> List[k8s.V1EnvVar]:
    """Build OpenTelemetry OTLP environment variables for node-local agent access.
    
    Uses Kubernetes Downward API to inject node IP, allowing pods to connect to
    DaemonSet-based telemetry agents (like Datadog) running on the same node.
    
    Args:
        config: Configuration dict that may contain 'otlp_enabled', 'otlp_port', 'otlp_protocol', 'otlp_profile'
        default_port: Default OTLP port if not specified (default: 4318)
        
    Returns:
        List of environment variables for OTLP configuration, or empty list if not enabled
    """
    if not config.get('otlp_enabled'):
        return []
    
    env_vars = [
        # Inject node IP via Downward API for DaemonSet-based agents
        k8s.V1EnvVar(
            name='NODE_IP',
            value_from=k8s.V1EnvVarSource(field_ref=k8s.V1ObjectFieldSelector(field_path='status.hostIP'))
        ),
        k8s.V1EnvVar(name='OTEL_ENABLED', value='true'),
        k8s.V1EnvVar(
            name='OTEL_EXPORTER_OTLP_ENDPOINT',
            value=f'http://$(NODE_IP):{config.get("otlp_port", default_port)}'
        )
    ]
    
    # Add protocol if specified
    if config.get('otlp_protocol'):
        env_vars.append(k8s.V1EnvVar(name='OTEL_EXPORTER_OTLP_PROTOCOL', value=config['otlp_protocol']))

    # Profile is model-sourced; the SDK reads it to decide resource-attribute inclusion.
    env_vars.append(
        k8s.V1EnvVar(name='DATASURFACE_OTLP_PROFILE', value=config.get('otlp_profile', 'prometheus'))
    )

    return env_vars


def build_safe_model_loader_env_var(config: Dict) -> k8s.V1EnvVar:
    """Propagate the pre-model bootstrap loader decision into a job pod."""
    configured = config.get('use_safe_model_loader', True)
    if isinstance(configured, str):
        enabled = configured.strip().lower() not in {'0', 'false', 'no', 'off'}
    else:
        enabled = bool(configured)
    return k8s.V1EnvVar(
        name='DATASURFACE_USE_SAFE_LOADER',
        value='true' if enabled else 'false',
    )


def build_safe_model_loader_env_vars(config: Dict) -> List[k8s.V1EnvVar]:
    """Propagate loader policy, selected topology, and false-positive attestations."""
    env_vars = [build_safe_model_loader_env_var(config)]
    passthrough = config.get('safe_loader_passthrough_env', {}) or {}
    if not isinstance(passthrough, dict):
        raise ValueError('safe_loader_passthrough_env must be an object')
    override_names = config.get(
        'safe_loader_passthrough_secret_override_names', []
    ) or []
    if (
        not isinstance(override_names, list)
        or any(not isinstance(name, str) for name in override_names)
    ):
        raise ValueError(
            'safe_loader_passthrough_secret_override_names must be a list of strings'
        )

    names = sorted(passthrough)
    for name in names:
        if not isinstance(name, str) or re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name) is None:
            raise ValueError(f'Invalid safe-loader passthrough environment variable name: {name!r}')
        if name in {
            'DATASURFACE_USE_SAFE_LOADER',
            'DATASURFACE_SAFE_LOADER_PASSTHROUGH_ENV',
            'DATASURFACE_SAFE_LOADER_PASSTHROUGH_SECRET_OVERRIDE_ENV',
        }:
            raise ValueError(f'Safe-loader control variable cannot be passed through: {name}')
        if not isinstance(passthrough[name], str):
            raise ValueError(f'Safe-loader passthrough value for {name} must be a string')
    invalid_overrides = sorted(set(override_names) - set(names))
    if invalid_overrides:
        raise ValueError(
            'Safe-loader secret override names are not selected for passthrough: '
            + ', '.join(invalid_overrides)
        )

    if names:
        env_vars.append(k8s.V1EnvVar(
            name='DATASURFACE_SAFE_LOADER_PASSTHROUGH_ENV',
            value=','.join(names),
        ))
        if override_names:
            env_vars.append(k8s.V1EnvVar(
                name='DATASURFACE_SAFE_LOADER_PASSTHROUGH_SECRET_OVERRIDE_ENV',
                value=','.join(sorted(set(override_names))),
            ))
        env_vars.extend(
            k8s.V1EnvVar(name=name, value=passthrough[name])
            for name in names
        )
    return env_vars

# Strongly-typed configs for better readability and tooling
class PlatformConfig(TypedDict):
    platform_name: str
    original_platform_name: str
    namespace_name: str
    datasurface_docker_image: str
    merge_db_credential_secret_name: str
    merge_db_credential_secret_type: str
    merge_db_driver: str
    merge_db_hostname: str
    merge_db_port: Optional[int]
    merge_db_database: str
    merge_db_query: NotRequired[str]
    merge_db_connect_args: NotRequired[Dict[str, Any]]
    git_credential_secret_name: str
    git_credential_secret_type: str
    git_ca_credential_secret_name: NotRequired[Optional[str]]
    git_ca_credential_secret_type: NotRequired[Optional[str]]
    git_ca_credential_name: NotRequired[Optional[str]]
    git_repo_type: str
    git_repo_url: str
    git_repo_owner: str
    git_repo_repo_name: str
    git_repo_branch: str
    git_credential_name: str
    git_cache_max_age_minutes: int
    git_cache_enabled: NotRequired[bool]
    rte_name: NotRequired[str]
    control_schema_name: NotRequired[str]
    phys_dag_table_name: str
    phys_dag_table_schema_name: NotRequired[str]
    phys_dag_table_object_name: NotRequired[str]
    phys_datatransformer_table_name: str
    phys_datatransformer_table_schema_name: NotRequired[str]
    phys_datatransformer_table_object_name: NotRequired[str]
    otlp_enabled: NotRequired[bool]
    otlp_port: NotRequired[int]
    otlp_protocol: NotRequired[str]
    otlp_profile: NotRequired[str]
    # Kubernetes activeDeadlineSeconds for bounded job pods; None = no deadline (see
    # job_pod_active_deadline_seconds). Absent on rows written before 1.40.7.
    job_pod_active_deadline_seconds: NotRequired[Optional[int]]
    use_safe_model_loader: NotRequired[bool]
    safe_loader_passthrough_env: NotRequired[Dict[str, str]]
    safe_loader_passthrough_secret_override_names: NotRequired[List[str]]


class StreamConfig(TypedDict):
    stream_key: str
    stream_label: NotRequired[str]
    schedule_string: str
    schedule_crons: NotRequired[List[str]]
    schedule_timezone: NotRequired[str]
    maintenance_windows: NotRequired[List[Dict[str, Any]]]
    maintenance_gate_windows: NotRequired[List[Dict[str, Any]]]
    trigger_config: NotRequired[Dict]
    store_name: str
    ingestion_type: NotRequired[str]
    source_credential_secret_name: NotRequired[str]
    source_credential_secret_type: NotRequired[str]
    oracle_root_credential_secret_name: NotRequired[str]
    oracle_root_credential_secret_type: NotRequired[str]
    source_detokenisation_credential_secret_name: NotRequired[str]
    source_detokenisation_credential_secret_type: NotRequired[str]
    source_hostkey_credential_secret_name: NotRequired[str]
    source_hostkey_credential_secret_type: NotRequired[str]
    source_ca_credential_secret_name: NotRequired[str]
    source_ca_credential_secret_type: NotRequired[str]
    source_schema_registry_credential_secret_name: NotRequired[str]
    source_schema_registry_credential_secret_type: NotRequired[str]
    source_openpgp_credential_secret_name: NotRequired[str]
    source_openpgp_credential_secret_type: NotRequired[str]
    source_openpgp_sender_credential_secret_name: NotRequired[str]
    source_openpgp_sender_credential_secret_type: NotRequired[str]
    detokenisation_probe_credentials: NotRequired[List[Dict[str, str]]]
    dataset_name: NotRequired[str]
    datasets: NotRequired[List[str]]
    single_dataset: NotRequired[bool]
    job_limits: NotRequired[Dict[str, str]]
    job_pod_active_deadline_seconds: NotRequired[Optional[int]]
    priority: NotRequired[int]
    tags: NotRequired[List[str]]


class DataTransformerConfig(TypedDict):
    workspace_name: str
    output_datastore_name: str
    output_stream_key: NotRequired[str]
    output_stream_label: NotRequired[str]
    # How the DT DAG starts: 'cron' (on schedule_string) or 'inputs' (no schedule; the platform's input-trigger
    # evaluator DAG starts it). Absent on rows written before trigger modes existed.
    trigger_mode: NotRequired[str]
    input_dataset_list: NotRequired[List[str]]
    output_dataset_list: NotRequired[List[str]]
    schedule_string: NotRequired[str]
    schedule_crons: NotRequired[List[str]]
    schedule_timezone: NotRequired[str]
    maintenance_windows: NotRequired[List[Dict[str, Any]]]
    maintenance_gate_windows: NotRequired[List[Dict[str, Any]]]
    job_limits: NotRequired[Dict[str, str]]
    output_job_limits: NotRequired[Dict[str, str]]
    job_pod_active_deadline_seconds: NotRequired[Optional[int]]
    # The output store's ingestion hint override for the output-ingestion pod.
    output_job_pod_active_deadline_seconds: NotRequired[Optional[int]]
    priority: NotRequired[int]
    git_credential_secret_name: NotRequired[str]
    git_credential_secret_type: NotRequired[str]
    dt_git_ca_credential_secret_name: NotRequired[str]
    dt_git_ca_credential_secret_type: NotRequired[str]
    dt_credential_secret_name: NotRequired[str]
    dt_credential_secret_type: NotRequired[str]
    # Warm code-artifact cache subPath key (0925-GIT-CACHE-RW-MOUNTS): this DataTransformer's
    # own dt/<key> subtree on git-cache-pvc. Precomputed by K8sUtils.derive_dt_cache_key at
    # config-write time (not here), so every pod of this DT reuses the same key across redeploys.
    # NotRequired covers rows written by an older image before this field existed; those DTs
    # just get no code-artifact cache mount (git_cache_enabled already gates the mount itself).
    dt_cache_key: NotRequired[str]
    spark_connect_credential_secret_name: NotRequired[str]
    spark_connect_credential_secret_type: NotRequired[str]
    # PSP merge credential used as the Databricks Jobs launcher. Present only for a
    # JavaSparkCodeArtifact whose resolved cluster is DatabricksConnectSparkCluster
    # with jobCompute. Older config rows omit it; the user-code task then stays on
    # the legacy in-process path. The secret is mounted on the fence and submit
    # launcher tasks, never on datatransformer_job.
    databricks_launcher_credential_secret_name: NotRequired[str]
    databricks_launcher_credential_secret_type: NotRequired[str]
    dt_databricks_launcher_fence_pod_name: NotRequired[str]
    dt_databricks_launcher_pod_name: NotRequired[str]
    tags: NotRequired[List[str]]


def datasurface_asset_uri(
    platform_config: PlatformConfig,
    store_name: str,
    dataset_name: str,
) -> str:
    """Return the stable, credential-free URI for one materialized dataset.

    Runtime environment and Data Platform are part of the identity because the same
    logical model can be materialized independently in several environments/platforms.
    Each path component is escaped so model names cannot change URI structure.
    """
    rte_name = str(platform_config.get('rte_name') or 'demo')
    platform_name = str(platform_config['original_platform_name'])
    components = [rte_name, platform_name, store_name, dataset_name]
    escaped = [quote(str(component), safe='') for component in components]
    return f"datasurface://{escaped[0]}/{escaped[1]}/{escaped[2]}/{escaped[3]}"


def build_asset_specs(
    platform_config: PlatformConfig,
    dataset_refs: List[Tuple[str, str]],
) -> List[Dict[str, str]]:
    """Build de-duplicated serializable Asset specifications in model order."""
    specs: List[Dict[str, str]] = []
    seen = set()
    for store_name, dataset_name in dataset_refs:
        ref = (str(store_name), str(dataset_name))
        if ref in seen:
            continue
        seen.add(ref)
        specs.append({
            'store_name': ref[0],
            'dataset_name': ref[1],
            'uri': datasurface_asset_uri(platform_config, ref[0], ref[1]),
        })
    return specs


def assets_from_specs(asset_specs: List[Dict[str, str]]) -> List[Asset]:
    return [Asset(spec['uri']) for spec in asset_specs]


def parse_dataset_refs(dataset_refs: List[str]) -> List[Tuple[str, str]]:
    """Parse the persisted ``store#dataset`` DataTransformer input identity."""
    parsed: List[Tuple[str, str]] = []
    for dataset_ref in dataset_refs:
        store_name, separator, dataset_name = str(dataset_ref).partition('#')
        if not separator or not store_name or not dataset_name:
            raise ValueError(
                f"Invalid DataSurface dataset reference '{dataset_ref}'; expected store#dataset"
            )
        parsed.append((store_name, dataset_name))
    return parsed


# Default arguments for the DAG
default_args = {
    'owner': 'datasurface',
    'depends_on_past': False,
    'start_date': datetime(2025, 1, 1),
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 0,  # No retries for infrastructure tasks - validation errors should fail immediately
    'retry_delay': timedelta(minutes=5),
    'priority_weight': SYSTEM_DAG_PRIORITY_WEIGHT,
    'weight_rule': SYSTEM_DAG_WEIGHT_RULE,
}

# Create the DAG.
# When num_shards > 1 each file is a distinct Airflow DAG: same static id would
# collide and leave shard rows undiscoverable (0721-YCP-1). Single-shard keeps
# the historical `{psp}_infrastructure` id for compatibility.

_INFRA_DAG_ID = 'demo-psp_infrastructure'

dag = DAG(
    _INFRA_DAG_ID,
    default_args=default_args,
    description='Infrastructure DAG for demo-psp Data Platform'
    + (' (shard 0)' if _num_shards > 1 else ''),
    schedule='*/5 * * * *',  # Run every 5 minutes to pick up model changes quickly
    catchup=False,
    max_active_runs=1,
    tags=['datasurface', 'infrastructure', 'demo-psp']
    + ([f'shard_{_shard_number}'] if _num_shards > 1 else []),
    is_paused_upon_creation=False  # Start unpaused so DAG is immediately active
)

# Start task
start_task = EmptyOperator(
    task_id='start_infrastructure_tasks',
    priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
    weight_rule=SYSTEM_DAG_WEIGHT_RULE,
    dag=dag
)

# ---------------------------------------------------------------------------
# Model-merge multi-container security split
#
# model-plan init  : git credential only; safe-loads eco.py; writes plan
# eso-reconcile    : ESO SA + short-lived projected token only; no git/DB
# model-publish    : merge DB and optional Kafka event credentials + projected
#                    K8s token for schema-DDL lease and post-publish ESO cleanup;
#                    no git; no eco.py
#
# Shared emptyDir holds plan artifacts. automountServiceAccountToken is false
# on the Pod so model-plan never receives a default token. eso-reconcile mounts
# eso-api-token when ESO is on. model-publish always mounts ddl-lease-token.
# One pod has one SA: lock-pod-sa when ESO is off, the ESO SA when ESO is on.
# The ESO SA is RoleBound to ingestion-lease-writer; do not add ESO verbs to
# lock-pod-sa (0823-MODEL-PUBLISH-DATABRICKS-DDL-LEASE-IDENTITY).
#
# The safe loader isolates only the environment. The model-plan container's image
# root is read-only, so repository code cannot plant a module in site-packages.
# Every volume model-plan can write is model-controlled. It shares only the
# plan volume, which trusted containers mount read-only. They do not mount
# /tmp or the checkout. They never run or write inside a model-plan volume,
# and they start Python with -P from a fixed image directory, so a planted
# package cannot shadow an import. The workspace emptyDir is publish's private
# scratch space. Every container sets working_dir: the compiled image's WORKDIR
# is /workspace/model, which would sit inside publish's /workspace mount
# (0925-MODEL-PUBLISH-CWD-HIJACK).
# ---------------------------------------------------------------------------
MODEL_MERGE_ESO_ENABLED = False
MODEL_MERGE_ESO_SA = 'demo-psp-model-merge-eso-sa'
MODEL_PLAN_DIR = '/model-plan'
MODEL_MERGE_WORKING_DIR = '/app'
MODEL_MERGE_IMAGE = 'registry.gitlab.com/datasurface-inc/datasurface/datasurface:v1.56.2'

GIT_CA_BUNDLE_DIR = '/etc/datasurface/ca-bundle'
GIT_CA_BUNDLE_PATH = '/etc/datasurface/ca-bundle/ca-certificates.crt'
PLATFORM_GIT_CA_SECRET_NAME = None
PLATFORM_GIT_CA_SECRET_TYPE = None
PLATFORM_GIT_CA_CREDENTIAL_NAME = None


def git_ca_pod_parts(ca_secret_names: List[Optional[str]], image: str, git_only: bool = False):
    """Build initContainer, volumes, mounts and env vars for private Git CA trust.

    Appends each Secret's CA_CERT PEM to the system/certifi trust store in a
    memory-backed emptyDir and exposes the combined bundle read-only to the main
    container via GIT_SSL_CAINFO, SSL_CERT_FILE and REQUESTS_CA_BUNDLE.

    git_only exports only GIT_SSL_CAINFO. DataTransformer user-code pods use it: the
    bundle is built in the DataSurface image, so exporting it as SSL_CERT_FILE or
    REQUESTS_CA_BUNDLE would replace the trust store of a customer DT image (and any
    corporate roots installed there) for all of the user code's HTTPS calls. DataSurface's
    own Git-host API calls pass the resolved bundle to requests explicitly.
    """
    unique_secrets: List[str] = []
    for secret_name in ca_secret_names:
        if secret_name and secret_name not in unique_secrets:
            unique_secrets.append(str(secret_name))
    if not unique_secrets:
        return [], [], [], []
    if len(unique_secrets) > 2:
        raise ValueError(f"At most two distinct Git CA secrets are supported per pod, got {len(unique_secrets)}")
    volumes = [
        k8s.V1Volume(
            name='git-ca-cert',
            secret=k8s.V1SecretVolumeSource(
                secret_name=unique_secrets[0],
                items=[k8s.V1KeyToPath(key='CA_CERT', path='ca.crt')],
            ),
        ),
    ]
    init_mounts = [
        k8s.V1VolumeMount(name='git-ca-cert', mount_path='/etc/datasurface/git-ca', read_only=True),
    ]
    init_args = ['--output', GIT_CA_BUNDLE_PATH, '--input', '/etc/datasurface/git-ca/ca.crt']
    if len(unique_secrets) == 2:
        volumes.append(
            k8s.V1Volume(
                name='dt-git-ca-cert',
                secret=k8s.V1SecretVolumeSource(
                    secret_name=unique_secrets[1],
                    items=[k8s.V1KeyToPath(key='CA_CERT', path='ca.crt')],
                ),
            )
        )
        init_mounts.append(
            k8s.V1VolumeMount(name='dt-git-ca-cert', mount_path='/etc/datasurface/dt-git-ca', read_only=True)
        )
        init_args.extend(['--input', '/etc/datasurface/dt-git-ca/ca.crt'])
    volumes.append(
        k8s.V1Volume(
            name='git-ca-bundle',
            empty_dir=k8s.V1EmptyDirVolumeSource(medium='Memory', size_limit='4Mi'),
        )
    )
    init_mounts.append(
        k8s.V1VolumeMount(name='git-ca-bundle', mount_path=GIT_CA_BUNDLE_DIR, read_only=False)
    )
    init_container = k8s.V1Container(
        name='git-ca-bundle-init',
        image=image,
        security_context=DATASURFACE_SAFE_LOADER_CONTAINER_SECURITY_CONTEXT,
        image_pull_policy='IfNotPresent',
        command=['python', '-P', '-m', 'datasurface.entrypoints.git_ca_bundle'],
        args=init_args,
        volume_mounts=init_mounts,
    )
    main_mounts = [
        k8s.V1VolumeMount(name='git-ca-bundle', mount_path=GIT_CA_BUNDLE_DIR, read_only=True),
    ]
    env_vars = [k8s.V1EnvVar(name='GIT_SSL_CAINFO', value=GIT_CA_BUNDLE_PATH)]
    if not git_only:
        env_vars.extend([
            k8s.V1EnvVar(name='SSL_CERT_FILE', value=GIT_CA_BUNDLE_PATH),
            k8s.V1EnvVar(name='REQUESTS_CA_BUNDLE', value=GIT_CA_BUNDLE_PATH),
        ])
    return volumes, main_mounts, env_vars, [init_container]

_model_merge_common_env = [
    k8s.V1EnvVar(name='DATASURFACE_PSP_NAME', value='demo-psp'),
    k8s.V1EnvVar(name='DATASURFACE_NAMESPACE', value='demo1-aws'),
    k8s.V1EnvVar(name='DATASURFACE_ESO_RECONCILE', value='auto'),
    k8s.V1EnvVar(name='DATASURFACE_ESO_PRUNE_GRACE_SECONDS', value='604800'),
]
_model_merge_common_env.extend(build_safe_model_loader_env_vars({
    'use_safe_model_loader': True,
    'safe_loader_passthrough_env': {},
    'safe_loader_passthrough_secret_override_names': [],
}))
_model_merge_common_env.extend(build_otlp_env_vars({
    'otlp_enabled': False,
    'otlp_port': 4318,
    
    'otlp_profile': 'prometheus',
}))

# Plan: Git credential only (never merge DB).
model_plan_env_vars = list(_model_merge_common_env)
model_plan_env_vars.extend(secret_manager.getCredential(
    'git',
    'API_TOKEN'
))

# ESO reconcile: no Git/DB credentials — only plan + API token volume.
eso_reconcile_env_vars = list(_model_merge_common_env)

# Publish: merge DB and optional Kafka event credentials + projected DDL-lease token (never Git).
model_publish_env_vars = list(_model_merge_common_env)
model_publish_env_vars.extend(secret_manager.getCredential(
    'postgres-demo-merge',
    'USER_PASSWORD'
))



# Freshness: merge read + Git model load + common OTLP settings; never CRG creds.
freshness_check_env_vars = list(_model_merge_common_env)
freshness_check_env_vars.extend(secret_manager.getCredential(
    'postgres-demo-merge',
    'USER_PASSWORD'
))
freshness_check_env_vars.extend(secret_manager.getCredential(
    'git',
    'API_TOKEN'
))
if PLATFORM_GIT_CA_SECRET_NAME and PLATFORM_GIT_CA_SECRET_TYPE:
    freshness_check_env_vars.extend(secret_manager.getCredential(
        PLATFORM_GIT_CA_SECRET_NAME,
        PLATFORM_GIT_CA_SECRET_TYPE,
    ))

# processCommands needs merge + git + CRG credentials (monolithic task), plus the source reader
# credential and SFTP host key of operational generic file-feed stores (skip/repair source reads).
process_commands_env_vars = list(_model_merge_common_env)
process_commands_env_vars.extend(secret_manager.getCredential(
    'postgres-demo-merge',
    'USER_PASSWORD'
))
process_commands_env_vars.extend(secret_manager.getCredential(
    'git',
    'API_TOKEN'
))
if PLATFORM_GIT_CA_SECRET_NAME and PLATFORM_GIT_CA_SECRET_TYPE:
    process_commands_env_vars.extend(secret_manager.getCredential(
        PLATFORM_GIT_CA_SECRET_NAME,
        PLATFORM_GIT_CA_SECRET_TYPE,
    ))

process_commands_env_vars.extend(secret_manager.getCredential('postgres-demo-merge', 'USER_PASSWORD'))

# File-feed repair and skip commands verify source identity in this trusted parent process.
# Operational generic file-feed stores need their ingestion source READER credential and,
# for SFTP, the pinned host key. SQL sources, DT run-as and bulk-writer credentials are excluded.


_GIT_PLAN_ARGS = [
    'planModelMerge',
    '--plan-dir', MODEL_PLAN_DIR,
    # model-plan mounts ONLY the model/ subPath of git-cache-pvc, read-write (red-team THREAT-01
    # follow-up, 2026-09-25): it runs eco.py, which the rest of this codebase treats as
    # untrusted, so it must never see commands/, dt/* or any other partition of the shared claim
    # -- exactly the same subPath rule every other RW writer on this claim follows. Its own model
    # cache therefore lives directly at this mount's root, the same path ring1's model/ mount uses
    # (0925-GIT-CACHE-RW-MOUNTS) -- ring1 is the SECOND trusted read-write writer of this
    # partition, per the Ring 1 ruling (Billy, 2026-09-25: "Ring 1 should be RW, it's no user
    # code"), never a read-only reader.
    '--git-repo-path', "/cache/git-cache",
    '--git-repo-type', "github",
    '--git-repo-url', "https://github.com",
    '--git-repo-owner', "billynewport",
    '--git-repo-name', "demo_aws_model",
    '--git-repo-branch', "main",
    '--git-platform-repo-credential-name', "git",


    '--git-release-selector-hex', "7b2274797065223a202256657273696f6e5061747465726e52656c6561736553656c6563746f72222c202276657273696f6e5061747465726e223a2022765b302d395d2b5c5c2e5b302d395d2b5c5c2e5b302d395d2b2d64656d6f222c202272656c6561736554797065223a2022737461626c655f6f6e6c79227d",


    '--use-git-cache',

    '--rte-name', "demo",
    '--max-cache-age-minutes', "5",
    '--psp', "Demo_PSP",
]

_model_merge_volumes = [
    k8s.V1Volume(name='model-plan', empty_dir=k8s.V1EmptyDirVolumeSource()),
    k8s.V1Volume(name='workspace', empty_dir=k8s.V1EmptyDirVolumeSource()),
]

_model_merge_volumes.append(
    k8s.V1Volume(
        name='git-model-cache',
        persistent_volume_claim=k8s.V1PersistentVolumeClaimVolumeSource(
            claim_name='git-cache-pvc'
        ),
    )
)
_model_merge_volumes.append(
    k8s.V1Volume(
        name='compiled-model-cache',
        persistent_volume_claim=k8s.V1PersistentVolumeClaimVolumeSource(
            claim_name='git-cache-pvc-compiled-models'
        ),
    )
)

if MODEL_MERGE_ESO_ENABLED:
    _model_merge_volumes.append(
        k8s.V1Volume(
            name='eso-api-token',
            projected=k8s.V1ProjectedVolumeSource(
                sources=[
                    k8s.V1VolumeProjection(
                        service_account_token=k8s.V1ServiceAccountTokenProjection(
                            path='token',
                            expiration_seconds=900,
                        )
                    ),
                    k8s.V1VolumeProjection(
                        config_map=k8s.V1ConfigMapProjection(
                            name='kube-root-ca.crt',
                            items=[k8s.V1KeyToPath(key='ca.crt', path='ca.crt')],
                        )
                    ),
                    k8s.V1VolumeProjection(
                        downward_api=k8s.V1DownwardAPIProjection(
                            items=[
                                k8s.V1DownwardAPIVolumeFile(
                                    path='namespace',
                                    field_ref=k8s.V1ObjectFieldSelector(
                                        field_path='metadata.namespace',
                                    ),
                                )
                            ]
                        )
                    ),
                ]
            ),
        )
    )

# Project token + cluster CA + namespace onto model-publish only. automount stays
# false so the git-credentialed model-plan init never receives a default token.
_model_merge_volumes.append(
    k8s.V1Volume(
        name='ddl-lease-token',
        projected=k8s.V1ProjectedVolumeSource(
            sources=[
                k8s.V1VolumeProjection(
                    service_account_token=k8s.V1ServiceAccountTokenProjection(
                        path='token',
                        expiration_seconds=900,
                    )
                ),
                k8s.V1VolumeProjection(
                    config_map=k8s.V1ConfigMapProjection(
                        name='kube-root-ca.crt',
                        items=[k8s.V1KeyToPath(key='ca.crt', path='ca.crt')],
                    )
                ),
                k8s.V1VolumeProjection(
                    downward_api=k8s.V1DownwardAPIProjection(
                        items=[
                            k8s.V1DownwardAPIVolumeFile(
                                path='namespace',
                                field_ref=k8s.V1ObjectFieldSelector(
                                    field_path='metadata.namespace',
                                ),
                            )
                        ]
                    )
                ),
            ]
        ),
    )
)

_plan_mounts = [
    k8s.V1VolumeMount(name='model-plan', mount_path=MODEL_PLAN_DIR),
]

# model-plan mounts ONLY the model/ subPath of git-cache-pvc, read-write -- never commands/,
# dt/* or the claim's unscoped root (red-team THREAT-01 follow-up, 2026-09-25). It runs eco.py,
# which the rest of this codebase treats as untrusted, so it must never be able to write into (or
# even see) another writer's partition. model/ writers: model-plan and ring1. Ring1's bootstrap
# job also safe-loads eco.py to build the Ecosystem it renders ring1 artifacts from, so
# model-plan is not unique in running eco.py either; it IS the one of the two that runs on every
# scheduled infra-DAG cycle (ring1's Job runs once per bootstrap, not on this recurring schedule),
# so it has the tighter no-merge-DB-credential env (model_plan_env_vars carries only the git
# credential, never merge_db_credential_secret_name) regardless. Every other RW writer on this
# claim (process_commands' commands/, each DataTransformer's own dt/<key>) follows the same
# subPath rule. _GIT_PLAN_ARGS points --git-repo-path directly at this mount's root.
_plan_mounts.append(
    k8s.V1VolumeMount(
        name='git-model-cache',
        mount_path='/cache/git-cache',
        sub_path='model',
        read_only=False,
    )
)


_safe_loader_volumes, _safe_loader_mounts = safe_loader_scratch('model-plan')
_model_merge_volumes.extend(_safe_loader_volumes)
for _safe_loader_mount in _safe_loader_mounts:
    _plan_mounts.append(_safe_loader_mount)

_model_plan_ca_init: list = []


_model_plan_container = k8s.V1Container(
    name='model-plan',
    # Python/model startup otherwise receives minimum CPU shares on busy nodes.
    resources=k8s.V1ResourceRequirements(requests={'cpu': '500m'}),
    image=MODEL_MERGE_IMAGE,
    security_context=DATASURFACE_SAFE_LOADER_CONTAINER_SECURITY_CONTEXT,
    image_pull_policy='IfNotPresent',
    env=_with_safe_loader_home(model_plan_env_vars),
    volume_mounts=_plan_mounts,
    working_dir=MODEL_MERGE_WORKING_DIR,
    command=['/bin/bash', '-c'],
    args=[
        'set -euo pipefail\n'
        'echo "model-plan: safe-loading eco.py and writing plan to ' + MODEL_PLAN_DIR + '"\n'
        + 'exec '
        + shlex.join(['python', '-P', '-m', 'datasurface.entrypoints.platform', *_GIT_PLAN_ARGS])
        + '\n'
    ],
)

_eso_mounts = [
    k8s.V1VolumeMount(name='model-plan', mount_path=MODEL_PLAN_DIR, read_only=True),
]
if MODEL_MERGE_ESO_ENABLED:
    _eso_mounts.append(
        k8s.V1VolumeMount(
            name='eso-api-token',
            mount_path='/var/run/secrets/kubernetes.io/serviceaccount',
            read_only=True,
        )
    )

_eso_plan_arguments = (
    '--plan-dir ' + shlex.quote(MODEL_PLAN_DIR) + ' --psp ' + shlex.quote("Demo_PSP")

)
_eso_reconcile_command = (
    'set -euo pipefail\n'
    'echo "eso-reconcile: applying ExternalSecrets from plan"\n'
    'python -P -m datasurface.entrypoints.platform reconcileExternalSecretsFromPlan '
    + _eso_plan_arguments + '\n'
    'echo "eso-reconcile: complete"\n'
)

_eso_reconcile_container = k8s.V1Container(
    name='eso-reconcile',
    resources=k8s.V1ResourceRequirements(requests={'cpu': '500m'}),
    image=MODEL_MERGE_IMAGE,
    security_context=DATASURFACE_CONTAINER_SECURITY_CONTEXT,
    image_pull_policy='IfNotPresent',
    env=eso_reconcile_env_vars,
    volume_mounts=_eso_mounts,
    working_dir=MODEL_MERGE_WORKING_DIR,
    command=['/bin/bash', '-c'],
    args=[_eso_reconcile_command],
)

_publish_mounts = [
    k8s.V1VolumeMount(name='model-plan', mount_path=MODEL_PLAN_DIR, read_only=True),
    # Private scratch for --output; model-plan does not mount it.
    k8s.V1VolumeMount(name='workspace', mount_path='/workspace'),
    k8s.V1VolumeMount(
        name='ddl-lease-token',
        mount_path='/var/run/secrets/kubernetes.io/serviceaccount',
        read_only=True,
    ),
]

_publish_mounts.append(
    k8s.V1VolumeMount(
        name='compiled-model-cache',
        mount_path='/cache/git-cache-compiled-models',
        read_only=False,
    )
)


_MODEL_PUBLISH_ARGS = [
    'publishModelMergePlan',
    '--plan-dir', MODEL_PLAN_DIR,
    '--output', '/workspace/generated_artifacts',
    '--psp', "Demo_PSP",
]

_MODEL_PUBLISH_ARGS.extend([
    '--compiled-model-cache-root', '/cache/git-cache-compiled-models',
])


# KubernetesPodOperator(do_xcom_push=True) mounts the XCom sidecar volume into the first
# container ("base") and publishes this file as the merge task's return_value XCom.
MODEL_MERGE_XCOM_RESULT_PATH = '/airflow/xcom/return.json'

# Main container name must be "base" for KubernetesPodOperator log collection.
_model_publish_container = k8s.V1Container(
    name='base',
    resources=k8s.V1ResourceRequirements(requests={'cpu': '500m'}),
    image=MODEL_MERGE_IMAGE,
    security_context=DATASURFACE_CONTAINER_SECURITY_CONTEXT,
    image_pull_policy='IfNotPresent',
    env=model_publish_env_vars,
    volume_mounts=_publish_mounts,
    working_dir=MODEL_MERGE_WORKING_DIR,
    command=['/bin/bash', '-c'],
    args=[
        'set -euo pipefail\n'
        'echo "model-publish: deserializing plan and publishing DAG rows"\n'
        + shlex.join(['python', '-P', '-m', 'datasurface.entrypoints.platform', *_MODEL_PUBLISH_ARGS]) + '\n'
        # Publish above stays fail-closed under set -e, so prune can only start after a
        # committed publication (#583 ordering). From here the publish is durable: a prune
        # error must not fail this task, because that would mark every downstream infra task
        # (factory, process_commands, freshness, security, metrics, table removal)
        # upstream_failed although the model merged. The prune exit code is handed to
        # eso_prune_status_task through the KPO XCom sidecar; that isolated leaf task fails
        # visibly instead.
        'echo "model-publish: retiring obsolete ExternalSecrets after publication"\n'
        'set +e\n'
        'python -P -m datasurface.entrypoints.platform pruneExternalSecretsFromPlan --execute '
        + _eso_plan_arguments + '\n'
        'eso_prune_exit_code=$?\n'
        'set -e\n'
        'if [ "$eso_prune_exit_code" -ne 0 ]; then '
        'echo "WARNING model-publish: ExternalSecret prune failed with exit code $eso_prune_exit_code '
        'after a committed publish; eso_prune_status_task will report it" >&2; fi\n'
        'printf \'{"eso_prune_exit_code": %d}\\n\' "$eso_prune_exit_code" > '
        + shlex.quote(MODEL_MERGE_XCOM_RESULT_PATH) + '\n'
        'echo "model-publish: complete"\n'
    ],
)

_model_merge_pod_spec = k8s.V1PodSpec(
    restart_policy='Never',
    automount_service_account_token=False,
    share_process_namespace=False,
    service_account_name=(
        MODEL_MERGE_ESO_SA if MODEL_MERGE_ESO_ENABLED else LOCK_POD_SERVICE_ACCOUNT
    ),
    image_pull_secrets=DATASURFACE_IMAGE_PULL_SECRETS,
    security_context=DATASURFACE_POD_SECURITY_CONTEXT,
    init_containers=cache_subpath_init_containers(
        _model_merge_volumes, _plan_mounts + _eso_mounts + _publish_mounts,
    ) + _model_plan_ca_init + [_model_plan_container, _eso_reconcile_container],
    containers=[_model_publish_container],
    volumes=_model_merge_volumes,
)

PLATFORM_CONTROL_POD_LABELS = {
    'datasurface.io/workload-type': 'platform-control',
}

if _is_control_plane_owner:
    merge_task = KubernetesPodOperator(
        task_id='infrastructure_merge_task',
        name='demo-psp-infra-merge',
        namespace='demo1-aws',
        full_pod_spec=k8s.V1Pod(spec=_model_merge_pod_spec),
        labels=PLATFORM_CONTROL_POD_LABELS,
        image_pull_secrets=DATASURFACE_IMAGE_PULL_SECRETS,
        security_context=DATASURFACE_POD_SECURITY_CONTEXT,
        container_security_context=DATASURFACE_CONTAINER_SECURITY_CONTEXT,
        on_finish_action="delete_succeeded_pod",
        get_logs=True,
        # The base container reports the post-publish ESO prune exit code here; see
        # eso_prune_status_task.
        do_xcom_push=True,
        startup_timeout_seconds=POD_STARTUP_TIMEOUT_SECONDS,
        priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
        weight_rule=SYSTEM_DAG_WEIGHT_RULE,
        dag=dag,
    )
else:
    merge_task = EmptyOperator(
        task_id='infrastructure_merge_task',
        priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
        weight_rule=SYSTEM_DAG_WEIGHT_RULE,
        dag=dag,
    )

# PROCESS COMMANDS Task - single-pass operator-command channel (git-based ops commands).
# Reads the cmd_<model-branch> commands manifest and processes any not-yet-processed dry-run/execute
# phases against the current model, recording each in the per-DP operations_log. The DAG's schedule
# is the poll (no long-lived daemon); idempotency comes from the operations_log. The cmd_ branch is
# opt-in — if it is absent or empty this is a no-op. It reuses the merge task's credentials (merge DB
# to write the log + run the ops; model Git to read the manifest). Trino/Databricks command claims
# are arbitrated by permanent database-catalog marker tables because their data tables do not enforce
# primary-key uniqueness. The narrow lock-pod service account remains necessary because individual
# stream-reset/repair commands can invoke the normal ingestion execution-lock path.
_PROCESS_COMMANDS_ARGS = [
    'processCommands', '--once',
    '--psp', "Demo_PSP",
    '--git-repo-path', "/cache/git-cache",
    '--git-repo-type', "github",
    '--git-repo-url', "https://github.com",
    '--git-repo-owner', "billynewport",
    '--git-repo-name', "demo_aws_model",
    '--git-repo-branch', "main",
    '--git-platform-repo-credential-name', "git",


    '--git-release-selector-hex', "7b2274797065223a202256657273696f6e5061747465726e52656c6561736553656c6563746f72222c202276657273696f6e5061747465726e223a2022765b302d395d2b5c5c2e5b302d395d2b5c5c2e5b302d395d2b2d64656d6f222c202272656c6561736554797065223a2022737461626c655f6f6e6c79227d",


    '--use-git-cache',
    '--commands-cache-path', "/cache/git-cache-commands",

    '--rte-name', "demo",
    '--max-cache-age-minutes', "5",
]

_process_commands_volumes = [
    k8s.V1Volume(
        name='git-cache-commands',
        persistent_volume_claim=k8s.V1PersistentVolumeClaimVolumeSource(
            claim_name='git-cache-pvc'
        )
    ),
    k8s.V1Volume(
        name='compiled-model-cache',
        persistent_volume_claim=k8s.V1PersistentVolumeClaimVolumeSource(
            claim_name='git-cache-pvc-compiled-models'
        )
    ),
]
# process_commands reads the compiled model model-merge published (never a source
# clone; compiled-model-cache is read-only). It is the exclusive, trusted writer of
# git-cache-pvc's commands/ subPath -- its own warm cmd_ branch cache, reachable by no
# DT and by no other pod (0925-GIT-CACHE-RW-MOUNTS).
_process_commands_mounts = [
    k8s.V1VolumeMount(
        name='git-cache-commands',
        mount_path='/cache/git-cache-commands',
        sub_path='commands',
        read_only=False,
    ),
    k8s.V1VolumeMount(
        name='compiled-model-cache',
        mount_path='/cache/git-cache-compiled-models',
        read_only=True
    )
]

_process_commands_scratch_volumes, _process_commands_scratch_mounts = safe_loader_scratch('process-commands')
_process_commands_ca_volumes: list = []
_process_commands_ca_mounts: list = []
_process_commands_ca_env: list = []
_process_commands_ca_init: list = []

_process_commands_volumes = list(_process_commands_volumes) + _process_commands_scratch_volumes + _process_commands_ca_volumes
_process_commands_mounts = list(_process_commands_mounts) + _process_commands_scratch_mounts + _process_commands_ca_mounts
process_commands_env_vars = list(process_commands_env_vars) + _process_commands_ca_env
if _is_control_plane_owner:
    _process_commands_init = cache_subpath_init_containers(_process_commands_volumes, _process_commands_mounts) + _process_commands_ca_init
    process_commands_task = KubernetesPodOperator(
        task_id='process_commands_task',
        container_resources=k8s.V1ResourceRequirements(requests={'cpu': '500m'}),
        name='demo-psp-process-commands',
        namespace='demo1-aws',
        image='registry.gitlab.com/datasurface-inc/datasurface/datasurface:v1.56.2',
        image_pull_secrets=DATASURFACE_IMAGE_PULL_SECRETS,
        security_context=DATASURFACE_POD_SECURITY_CONTEXT,
        container_security_context=DATASURFACE_SAFE_LOADER_CONTAINER_SECURITY_CONTEXT,
        cmds=['python', '-m', 'datasurface.entrypoints.platform'],
        arguments=_PROCESS_COMMANDS_ARGS,
        env_vars=_with_safe_loader_home(process_commands_env_vars),  # type: ignore  # merge + git + all CRG creds (ResetCQRS) + manifest-repair source readers
        labels=PLATFORM_CONTROL_POD_LABELS,
        service_account_name=LOCK_POD_SERVICE_ACCOUNT,
        automount_service_account_token=True,
        volumes=_process_commands_volumes,
        volume_mounts=_process_commands_mounts,
        # #776: commands/ is created unprivileged before the kubelet would create it as root.
        init_containers=_process_commands_init,
        on_finish_action="delete_succeeded_pod",
        get_logs=True,
        startup_timeout_seconds=POD_STARTUP_TIMEOUT_SECONDS,
        priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
        weight_rule=SYSTEM_DAG_WEIGHT_RULE,
        dag=dag
    )
else:
    process_commands_task = EmptyOperator(
        task_id='process_commands_task',
        priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
        weight_rule=SYSTEM_DAG_WEIGHT_RULE,
        dag=dag,
    )

# Reconcile Views Task removed - now handled by DC-level reconcile DAGs (every 15 minutes)
# Legacy reconcile_views_task is replaced by dedicated per-DataContainer reconcile DAGs
# See load_dc_reconcile_configurations() for the new approach

# Metrics Collector Task - Placeholder for future metrics collection
metrics_collector_task = EmptyOperator(
    task_id='metrics_collector_task',
    priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
    weight_rule=SYSTEM_DAG_WEIGHT_RULE,
    dag=dag
)

# Apply Security Task - Placeholder for future security operations
apply_security_task = EmptyOperator(
    task_id='apply_security_task',
    priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
    weight_rule=SYSTEM_DAG_WEIGHT_RULE,
    dag=dag
)

# Table Removal Task - Placeholder for future table cleanup operations
table_removal_task = EmptyOperator(
    task_id='table_removal_task',
    priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
    weight_rule=SYSTEM_DAG_WEIGHT_RULE,
    dag=dag
)

# Copy the exact factory DAG creation logic from the original templates
# This is identical to yellow_platform_factory_dag.py.j2 functionality

def create_ingestion_stream_dag(platform_config: PlatformConfig, stream_config: StreamConfig) -> DAG:
    """Create a single ingestion stream DAG from configuration - identical to original template"""
    platform_name = platform_config['platform_name']
    stream_key = stream_config['stream_key']
    schedule_string = stream_config['schedule_string']
    trigger_config = stream_config.get('trigger_config', {})
    tag_list = stream_config.get('tags', [])
    # The canonical key can contain '#' or exceed Kubernetes' 63-character
    # label-value limit. The config writer supplies a bounded, collision-safe
    # label value; retain the full key in an annotation for exact correlation.
    stream_pod_labels = {}
    if stream_config.get('stream_label'):
        stream_pod_labels['datasurface.io/ingestion-stream'] = stream_config['stream_label']
    stream_pod_annotations = {
        'datasurface.io/ingestion-stream-key': stream_key,
    }
    output_asset_specs = build_asset_specs(
        platform_config,
        [(stream_config['store_name'], dataset_name)
         for dataset_name in stream_config.get('datasets', [])],
    )
    output_assets = assets_from_specs(output_asset_specs)

    # Default arguments for the DAG
    default_args = INGESTION_DAG_DEFAULT_ARGS

    def _default_truthy(v):
        return v not in (0, '0', '', None, False)

    def _eval_success_condition(value, condition):
        if condition is None or str(condition).strip() == '':
            return _default_truthy(value)
        cond = str(condition).strip()
        for op in ('>=', '<=', '==', '!=', '>', '<'):
            if cond.startswith(op):
                rhs_raw = cond[len(op):].strip()
                try:
                    if rhs_raw.startswith("'") and rhs_raw.endswith("'"):
                        rhs = rhs_raw[1:-1]
                    elif rhs_raw.startswith('"') and rhs_raw.endswith('"'):
                        rhs = rhs_raw[1:-1]
                    elif '.' in rhs_raw:
                        rhs = float(rhs_raw)
                    else:
                        rhs = int(rhs_raw)
                except ValueError:
                    rhs = rhs_raw
                if op == '>=':
                    return value >= rhs
                if op == '<=':
                    return value <= rhs
                if op == '==':
                    return value == rhs
                if op == '!=':
                    return value != rhs
                if op == '>':
                    return value > rhs
                if op == '<':
                    return value < rhs
        return _default_truthy(value)

    def _check_sensor_trigger():
        tcfg = trigger_config or {}
        ttype = tcfg.get('type')
        if ttype == 'FileExistsTrigger':
            filepath = tcfg.get('filepath')
            return bool(filepath and os.path.exists(filepath))
        if ttype == 'HttpReadyTrigger':
            endpoint = tcfg.get('endpoint')
            method = tcfg.get('method', 'GET')
            headers = tcfg.get('headers') or {}
            expected = int(tcfg.get('expected_status', 200))
            response_check = tcfg.get('response_check')
            if not endpoint:
                return False
            req = urllib.request.Request(endpoint, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    if resp.status != expected:
                        return False
                    if response_check:
                        body = resp.read().decode('utf-8', errors='replace')
                        if str(response_check).startswith('re:'):
                            return re.search(str(response_check)[3:], body) is not None
                        return str(response_check) in body
                    return True
            except urllib.error.URLError:
                return False
        if ttype == 'SqlConditionTrigger':
            cred_name = tcfg.get('credential_secret_name')
            if not cred_name:
                return False
            user = os.getenv(f"{cred_name}_USER")
            password = os.getenv(f"{cred_name}_PASSWORD")
            if not user or not password:
                return False
            engine = create_database_connection(
                tcfg.get('db_driver'),
                user,
                password,
                tcfg.get('db_hostname'),
                int(tcfg.get('db_port')),
                tcfg.get('db_database'),
                tcfg.get('db_query'),
                # useTLS settings that cannot travel in the URL (Oracle's TCPS descriptor).
                connect_args=tcfg.get('db_connect_args') or None,
            )
            try:
                with engine.begin() as conn:
                    result = conn.execute(text(tcfg.get('sql')))
                    row = result.fetchone()
                    first_cell = row[0] if row is not None and len(row) > 0 else None
                    return _eval_success_condition(first_cell, tcfg.get('success_condition'))
            finally:
                engine.dispose()
        if ttype == 'CloudObjectTrigger':
            if tcfg.get('data_container_type') == 'AzureObjectContainer':
                # Azure Blob polls only in the isolated sensor pod, which holds the trigger
                # credential. Lint requires a credential, so this worker path is unreachable
                # for a linted model; fail loudly rather than poll with the worker's identity.
                raise RuntimeError(
                    'Azure Blob CloudObjectTrigger must run in the isolated sensor pod'
                )
            local_base = tcfg.get('local_base_path')
            key = tcfg.get('key')
            if local_base and key:
                return os.path.exists(os.path.join(local_base, key))
            bucket = tcfg.get('bucket')
            if not bucket or not key:
                return False
            try:
                import boto3
                s3_kwargs = {}
                if tcfg.get('aws_region'):
                    s3_kwargs['region_name'] = tcfg.get('aws_region')
                if tcfg.get('s3_endpoint_url'):
                    s3_kwargs['endpoint_url'] = tcfg.get('s3_endpoint_url')
                cred_name = tcfg.get('credential_secret_name')
                if cred_name:
                    access_key = os.getenv(f"{cred_name}_API_KEY")
                    secret_key = os.getenv(f"{cred_name}_API_SECRET")
                    if access_key and secret_key:
                        s3_kwargs['aws_access_key_id'] = access_key
                        s3_kwargs['aws_secret_access_key'] = secret_key
                        # Optional AWS STS session token (the secret's SESSION_TOKEN key).
                        session_token = os.getenv(f"{cred_name}_SESSION_TOKEN")
                        if session_token:
                            s3_kwargs['aws_session_token'] = session_token
                client_s3 = boto3.client('s3', **s3_kwargs)
                client_s3.head_object(Bucket=bucket, Key=key)
                return True
            except Exception:
                return False
        return True

    # Create the DAG
    dag_schedule = build_airflow_schedule(
        schedule_string,
        stream_config.get('schedule_crons'),
        stream_config.get('schedule_timezone'),
    )
    dag = DAG(
        f'{platform_name}__{stream_key}_ingestion',
        default_args=default_args,
        description=f'Ingestion Stream DAG for {platform_name}__{stream_key}',
        schedule=dag_schedule,  # External trigger schedule
        max_active_runs=1,
        catchup=False,
        is_paused_upon_creation=False,  # Start unpaused so DAGs are immediately active
        tags=tag_list
    )

    # Environment variables for the job - combining literal and secret-based vars
    env_vars = build_common_env_vars(platform_config)

    # Source database credentials for SQL snapshot ingestion (only if different from merge store)
    maybe_add_source_db_env(env_vars, platform_config, stream_config)
    # Trigger credentials belong only on the isolated process that performs the
    # poll. They must never be appended to the ingestion KPO while a separate
    # Airflow worker executes the sensor (0721-DT-2).
    trigger_sensor_env_vars = []
    t_cred_name = trigger_config.get('credential_secret_name')
    t_cred_type = trigger_config.get('credential_secret_type')
    if t_cred_name and t_cred_type:
        trigger_sensor_env_vars.extend(
            secret_manager.getCredential(t_cred_name, t_cred_type)
        )

    # Function to determine next action based on job return code
    def determine_next_action(**context):
        """Decide next action from the job's XCom-pushed result code (strict mode for ingestion).

        The job pod publishes its result code through the KPO XCom sidecar; parsing the
        executor-local log file remains only as a fallback for pods that pushed no XCom
        (it breaks under remote logging / distributed executors)."""
        dag_run = context['dag_run']
        task_name = "snapshot_merge_job"
        ti = context['ti']

        try:
            code = get_result_code_from_xcom(ti, task_name)
            if code is not None:
                materializations = get_committed_materializations_from_xcom(ti, task_name)
                try:
                    terminal_decision = choose_next_action_from_result_code(code, strict=True)
                except Exception as error:
                    # A pod can commit durable batches and then fail on a later
                    # batch. Publish those already-committed Asset events before
                    # routing the DAG to its failure leaf; suppressing them
                    # loses real materializations and stalls asset-driven
                    # consumers. The failure still remains visible to Airflow.
                    if not materializations:
                        raise
                    terminal_decision = 'record_ingestion_failure'
                    ti.xcom_push(key='failure_reason', value=str(error))
            else:
                _warn_xcom_result_missing(task_name)
                content = read_latest_task_log(dag_run.dag_id, dag_run.run_id, task_name)
                task_state = _get_task_instance_state(
                    dag_run.dag_id, dag_run.run_id, task_name
                )
                terminal_decision, materializations, fallback_payload = get_job_outcome_from_log(
                    content, strict=True, task_state=task_state
                )
                if fallback_payload is not None:
                    ti.xcom_push(key='fallback_job_result', value=fallback_payload)
        except Exception as e:
            task_state = _get_task_instance_state(dag_run.dag_id, dag_run.run_id, task_name)
            if task_state == 'success':
                reason = f"{task_name} succeeded but result handling failed: {e}"
            else:
                if task_state:
                    reason = (
                        f"{task_name} finished in state {task_state}; "
                        + f"result handling failed: {e}"
                    )
                else:
                    reason = (
                        f"{task_name} did not succeed (task state unavailable); "
                        + f"result handling failed: {e}"
                    )
            # Route through the second branch so the failure task is not
            # pre-skipped by this first BranchPythonOperator.  The second
            # branch will select the failure leaf after any publication step.
            ti.xcom_push(key='branch_success', value=True)
            ti.xcom_push(key='failure_reason', value=reason)
            ti.xcom_push(key='terminal_decision', value='record_ingestion_failure')
            return 'route_without_asset_publish'

        # Airflow 3.x: Explicitly push XCom to ensure downstream tasks can detect success
        # BranchPythonOperator auto-push may not work reliably in Airflow 3.x SDK
        if materializations and not output_asset_specs:
            # Config rows written by a pre-asset image carry no dataset list, so this DAG
            # declares no Asset outlets. Publishing would fail the exact-set outlet check
            # and fail a successful run; skip publication until model merge rewrites the row.
            _logger.warning(
                "Job reported committed materializations but the stream config row carries "
                "no dataset list (pre-asset config row); skipping Asset event publication "
                "until the infrastructure DAG regenerates the row."
            )
        # Do not self-retrigger a KEEP_WORKING loop across a planned maintenance window.
        # For scheduled DAGs, route to wait_for_trigger (the timetable wakes the DAG once
        # maintenance clears). For ExternallyTriggered DAGs (dag_schedule is None), defer
        # via wait_for_maintenance_end so unfinished work resumes automatically after maintenance
        # rather than stalling after the trigger service already marked the event DISPATCHED.
        if (
            terminal_decision == 'reschedule_immediately'
            and is_in_maintenance_window(
                datetime.now(timezone.utc),
                stream_config.get('maintenance_windows'),
            )
        ):
            if dag_schedule is None:
                _logger.info(
                    f"ExternallyTriggered ingestion {platform_name}__{stream_key} is inside a "
                    "planned maintenance window; deferring continuation until maintenance ends."
                )
                terminal_decision = 'wait_for_maintenance_end'
            else:
                _logger.info(
                    f"Ingestion {platform_name}__{stream_key} is inside a planned maintenance window; "
                    "suppressing reschedule_immediately and waiting for the next scheduled trigger."
                )
                terminal_decision = 'wait_for_trigger'

        branch_decision = (
            'publish_asset_events'
            if materializations and output_asset_specs
            else terminal_decision
            if terminal_decision == 'record_ingestion_failure'
            else 'route_without_asset_publish'
        )
        ti.xcom_push(key='branch_success', value=True)
        ti.xcom_push(key='terminal_decision', value=terminal_decision)
        ti.xcom_push(key='branch_decision', value=branch_decision)
        return branch_decision

    # Job task
    job_args = [
        '--platform-name', platform_config['original_platform_name'],
        '--store-name', stream_config['store_name'],
        '--operation', 'snapshot-merge',
        '--git-repo-path', '/cache/git-cache',  # Use cache mount path
        '--git-repo-type', platform_config['git_repo_type'],
        '--git-repo-url', platform_config['git_repo_url'],
        '--git-repo-owner', platform_config['git_repo_owner'],
        '--git-repo-name', platform_config['git_repo_repo_name'],
        '--git-repo-branch', platform_config['git_repo_branch'],
        '--git-platform-repo-credential-name', platform_config['git_credential_name'],
        '--rte-name', 'demo',
        '--max-cache-age-minutes', str(platform_config['git_cache_max_age_minutes'])  # Cache freshness threshold
    ]

    if platform_config.get('git_ca_credential_name'):
        job_args.extend(['--git-ca-certificate-credential-name', platform_config['git_ca_credential_name']])

    # Add release selector if provided (hex-encoded, no quoting issues)
    if platform_config.get('git_release_selector'):
        job_args.extend(['--git-release-selector-hex', platform_config['git_release_selector']])

    if platform_config.get('git_cache_enabled'):
        job_args.append('--use-git-cache')  # Enable cache usage
    else:
        job_args.append('--no-use-git-cache')

    # Add dataset name if present
    if stream_config.get('dataset_name'):
        job_args.extend(['--dataset-name', stream_config['dataset_name']])

    # Git cache mounts
    _vols, _mounts = git_cache_mounts(platform_config.get('git_cache_enabled'))

    job = build_pod_operator(
        task_id='snapshot_merge_job',
        # Pod name precomputed (RFC-1123-normalized) by the yellow_dp config writer;
        # the f-string fallback covers config rows written by an older image.
        name=stream_config.get('pod_name') or f"{platform_name}-{stream_key.replace('-', '_')}-job",
        namespace=platform_config['namespace_name'],
        image=platform_config['datasurface_docker_image'],
        # cr-F4: one retry, only for classified-transient failures.
        transient_retry=True,
        cmds=['python', '-m', 'datasurface.entrypoints.jobs'],
        arguments=job_args,
        env_vars=env_vars,
        image_pull_policy='IfNotPresent',
        service_account_name=LOCK_POD_SERVICE_ACCOUNT,
        automount_service_account_token=True,
        volumes=_vols,
        volume_mounts=_mounts,
        git_ca_secret_names=[platform_config.get('git_ca_credential_secret_name')],
        resources=pod_resources_from_limits(
            stream_config.get('job_limits', {}),
            # Fallback mirrors the coded built-in in yellow_dp.getIngestionJobLimits (256M
            # requested / 1G limit); a 256Mi limit here is an OOM-prone degenerate path.
            {'requested_memory': '256Mi', 'requested_cpu': '100m', 'limits_memory': '1Gi', 'limits_cpu': '1000m'}
        ),
        dag=dag,
        workload_type='ingestion',
        priority_weight=stream_config.get('priority', 0),
        weight_rule='absolute',
        labels=stream_pod_labels,
        annotations=stream_pod_annotations,
        # The job writes its result code to /airflow/xcom/return.json; the sidecar publishes
        # it so check_result can branch without reading executor-local log files.
        do_xcom_push=True,
        # The continuous low-latency ingestion/DT pod runs forever (reloads model from cache), so it
        # must NOT be killed by a fixed timeout. Bounded scheduled pods (reconcile, CQRS) keep the
        # finite default. This is the only pod that opts out.
        execution_timeout=None if LOW_LATENCY_CONTINUOUS_INGESTION else JOB_EXECUTION_TIMEOUT,
        active_deadline_seconds=job_pod_active_deadline_seconds(
            None if LOW_LATENCY_CONTINUOUS_INGESTION else JOB_EXECUTION_TIMEOUT, stream_config, platform_config),
    )

    # Sensor gate for condition-based triggers
    sensor_task = None
    ttype = trigger_config.get('type')
    credential_bearing_sensor = (
        ttype == 'SqlConditionTrigger'
        or (
            ttype == 'CloudObjectTrigger'
            and bool(trigger_config.get('credential_secret_name'))
            and not bool(trigger_config.get('local_base_path'))
        )
    )
    if credential_bearing_sensor:
        sensor_name_base = (
            stream_config.get('pod_name')
            or f"{platform_name}-{stream_key.replace('_', '-')}"
        )
        sensor_task = build_pod_operator(
            task_id='wait_for_sensor_trigger',
            name=f"{sensor_name_base}-sensor"[:63].rstrip('-'),
            namespace=platform_config['namespace_name'],
            image=platform_config['datasurface_docker_image'],
            cmds=['python', '-m', 'datasurface.entrypoints.sensor'],
            arguments=[
                '--config-json-base64',
                # KubernetesPodOperator templates ``arguments`` through Airflow's
                # Jinja environment. Base64 is deliberately template-opaque, so
                # model-authored SQL/object keys containing Jinja delimiters reach
                # the sensor literally instead of becoming Airflow expressions.
                base64.b64encode(
                    json.dumps(
                        trigger_config, separators=(',', ':')
                    ).encode('utf-8')
                ).decode('ascii'),
            ],
            env_vars=trigger_sensor_env_vars,
            image_pull_policy='IfNotPresent',
            volumes=[],
            volume_mounts=[],
            resources=pod_resources_from_limits(
                stream_config.get('job_limits', {}),
                {
                    'requested_memory': '128Mi',
                    'requested_cpu': '50m',
                    'limits_memory': '512Mi',
                    'limits_cpu': '500m',
                },
            ),
            dag=dag,
            workload_type='ingestion',
            labels=stream_pod_labels,
            annotations=stream_pod_annotations,
            deferrable=trigger_config.get('mode', 'reschedule') == 'reschedule',
            execution_timeout=timedelta(
                seconds=max(
                    60,
                    int(trigger_config.get('timeout', 3600)) + 60,
                )
            ),
            automount_service_account_token=False,
        )
    elif ttype in ('FileExistsTrigger', 'HttpReadyTrigger', 'CloudObjectTrigger'):
        sensor_task = PythonSensor(
            task_id='wait_for_sensor_trigger',
            python_callable=_check_sensor_trigger,
            mode=trigger_config.get('mode', 'reschedule'),
            timeout=int(trigger_config.get('timeout', 3600)),
            poke_interval=int(trigger_config.get('poke_interval', 60)),
            dag=dag
        )

    # Branch operator
    branch = BranchPythonOperator(
        task_id='check_result',
        python_callable=determine_next_action,
        dag=dag,
        trigger_rule='all_done'  # Run even after pod failure so the DAG can finalize cleanly
    )

    def record_ingestion_failure(**context):
        ti = context['ti']
        reason = ti.xcom_pull(task_ids='check_result', key='failure_reason')
        raise Exception(
            "Ingestion job failed. Original pod/task logs remain on snapshot_merge_job. "
            + f"Reason: {reason or 'unknown failure'}"
        )

    failure = PythonOperator(
        task_id='record_ingestion_failure',
        python_callable=record_ingestion_failure,
        trigger_rule='none_failed_min_one_success',
        dag=dag
    )

    # Reschedule immediately
    reschedule = TriggerDagRunOperator(
        task_id='reschedule_immediately',
        trigger_dag_id=f'{platform_name}__{stream_key}_ingestion',  # Trigger the SAME DAG
        conf={'triggered_by': 'reschedule'},
        trigger_rule='none_failed_min_one_success',
        dag=dag
    )

    # Wait for trigger
    wait = EmptyOperator(
        task_id='wait_for_trigger',
        trigger_rule='none_failed_min_one_success',
        dag=dag
    )

    publish_assets = PythonOperator(
        task_id='publish_asset_events',
        python_callable=publish_committed_asset_events,
        op_kwargs={
            'result_task_id': 'snapshot_merge_job',
            'expected_asset_specs': output_asset_specs,
        },
        outlets=output_assets,
        dag=dag,
    )

    route_after_asset_publish = BranchPythonOperator(
        task_id='route_after_asset_publish',
        python_callable=choose_next_action_after_asset_publish,
        op_kwargs={'branch_task_id': 'check_result'},
        dag=dag,
    )

    route_without_asset_publish = BranchPythonOperator(
        task_id='route_without_asset_publish',
        python_callable=choose_next_action_after_asset_publish,
        op_kwargs={'branch_task_id': 'check_result'},
        dag=dag,
    )

    # Cleanup task - check for failures and propagate to fail the DAG run
    # Airflow 3.x Bug Workaround: DAG runs show as success if final leaf task succeeds,
    # even when upstream tasks failed. We must explicitly check and raise an exception.
    def cleanup_and_check_failures(**context):
        # Airflow 3.x: Check if branch task (check_result) ran successfully
        # We use an explicit XCom key 'branch_success' pushed by determine_next_action
        ti = context['ti']
        
        # Check for our explicit success marker pushed by the branch task
        branch_success = ti.xcom_pull(task_ids='check_result', key='branch_success')
        
        terminal_decision = ti.xcom_pull(
            task_ids='check_result', key='terminal_decision'
        )
        if (
            branch_success is True
            and terminal_decision in ('reschedule_immediately', 'wait_for_trigger', 'wait_for_maintenance_end')
        ):
            # Result parsing, optional Asset publication, and the selected terminal action
            # all completed. The cleanup trigger rule runs only after one terminal action
            # succeeds and neither terminal action fails.
            return "Cleanup complete - DAG succeeded"
        
        # Branch didn't run or didn't push success marker - critical tasks must have failed
        failure_reason = ti.xcom_pull(task_ids='check_result', key='failure_reason')
        raise Exception(
            "Ingestion DAG failed - snapshot_merge_job did not complete successfully. "
            + f"Check task logs for details. Reason: {failure_reason or 'unknown failure'}; "
            + f"terminal_task={terminal_decision or 'unknown'}"
        )

    # This join runs only after a terminal success; failures propagate as upstream_failed.
    cleanup_task = PythonOperator(
        task_id='cleanup_ingestion',
        python_callable=cleanup_and_check_failures,
        dag=dag,
        trigger_rule='none_failed_min_one_success'
    )

    # Runtime maintenance gates: guard delayed/queued runs against launching inside a blackout.
    # For scheduled DAGs, ShortCircuitOperator skips the delayed run (the timetable resumes after
    # maintenance). For ExternallyTriggered DAGs (dag_schedule is None), use a reschedule-mode
    # PythonSensor so dispatched external events wait without holding a worker slot and run once
    # maintenance ends instead of being dropped.
    maint_gate_windows = stream_config.get('maintenance_gate_windows')
    all_maint_windows = stream_config.get('maintenance_windows')
    maintenance_gate = None
    if maint_gate_windows:
        if dag_schedule is None:
            maintenance_gate = PythonSensor(
                task_id='maintenance_window_gate',
                python_callable=lambda _windows=maint_gate_windows: not is_in_maintenance_window(
                    datetime.now(timezone.utc), _windows
                ),
                mode='reschedule',
                poke_interval=60,
                timeout=7 * 24 * 3600,
                dag=dag,
            )
        else:
            maintenance_gate = ShortCircuitOperator(
                task_id='maintenance_window_gate',
                python_callable=lambda _windows=maint_gate_windows: not is_in_maintenance_window(
                    datetime.now(timezone.utc), _windows
                ),
                dag=dag,
            )
    # A sensor-triggered run can pass the pre-sensor gate before maintenance starts, wait for
    # the sensor condition, and finish inside the blackout. Recheck after the sensor succeeds
    # before releasing the ingestion job pod.
    post_sensor_maintenance_gate = None
    if sensor_task and all_maint_windows:
        post_sensor_maintenance_gate = ShortCircuitOperator(
            task_id='post_sensor_maintenance_window_gate',
            python_callable=lambda _windows=all_maint_windows: not is_in_maintenance_window(
                datetime.now(timezone.utc), _windows
            ),
            dag=dag,
        )

    # Deferred continuation branch for ExternallyTriggered DAGs (dag_schedule is None):
    # if KEEP_WORKING lands during maintenance, wait in reschedule mode until maintenance clears
    # and then trigger the continuation run.
    wait_for_maintenance_end = None
    reschedule_after_maintenance = None
    if dag_schedule is None and all_maint_windows:
        wait_for_maintenance_end = PythonSensor(
            task_id='wait_for_maintenance_end',
            python_callable=lambda _windows=all_maint_windows: not is_in_maintenance_window(
                datetime.now(timezone.utc), _windows
            ),
            mode='reschedule',
            poke_interval=60,
            timeout=7 * 24 * 3600,
            trigger_rule='none_failed_min_one_success',
            dag=dag,
        )
        reschedule_after_maintenance = TriggerDagRunOperator(
            task_id='reschedule_after_maintenance',
            trigger_dag_id=f'{platform_name}__{stream_key}_ingestion',
            conf={'triggered_by': 'reschedule'},
            dag=dag,
        )

    # Set up dependencies
    if sensor_task:
        if maintenance_gate:
            maintenance_gate >> sensor_task
        if post_sensor_maintenance_gate:
            sensor_task >> post_sensor_maintenance_gate >> job
        else:
            sensor_task >> job
    elif maintenance_gate:
        maintenance_gate >> job
    job >> branch
    branch >> [route_without_asset_publish, publish_assets]
    if wait_for_maintenance_end is not None and reschedule_after_maintenance is not None:
        route_without_asset_publish >> [reschedule, wait_for_maintenance_end, wait, failure]
        publish_assets >> route_after_asset_publish
        route_after_asset_publish >> [reschedule, wait_for_maintenance_end, wait, failure]
        wait_for_maintenance_end >> reschedule_after_maintenance
        [reschedule, reschedule_after_maintenance, wait] >> cleanup_task
    else:
        route_without_asset_publish >> [reschedule, wait, failure]
        publish_assets >> route_after_asset_publish
        route_after_asset_publish >> [reschedule, wait, failure]
        [reschedule, wait] >> cleanup_task

    return dag

def _parse_query_params(query_driver: Optional[Union[str, Dict[str, str]]]) -> Optional[Dict[str, str]]:
    if query_driver in (None, '', 'None'):
        return None
    if isinstance(query_driver, dict):
        return query_driver
    try:
        parsed = json.loads(query_driver)
    except Exception:
        return {"driver": query_driver}
    return parsed if isinstance(parsed, dict) else {"driver": query_driver}


def _private_key_connect_args(private_key_content: str, passphrase: str) -> Dict[str, Any]:
    from cryptography.hazmat.backends import default_backend
    from cryptography.hazmat.primitives import serialization

    private_key = serialization.load_pem_private_key(
        private_key_content.encode('utf-8'),
        password=passphrase.encode('utf-8') if passphrase else None,
        backend=default_backend(),
    )
    private_key_der = private_key.private_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    return {"private_key": private_key_der}


def _postgres_keypair_connect_args(
    credential_secret_name: str,
    private_key_content: str,
    passphrase: Optional[str] = None,
) -> Tuple[Dict[str, Any], Optional[str]]:
    """Let the authoritative TLS rule decide whether credential material is needed.

    The credential's PASSPHRASE decrypts an encrypted client key (libpq ``sslpassword``)."""
    try:
        return build_postgres_keypair_connect_args(
            private_key_content, environ=os.environ,
            tls_material_loader=lambda: secret_manager.getPrivateKeyAuthTlsMaterial(credential_secret_name),
            passphrase=passphrase)
    except ValueError as exc:
        raise ValueError(f"PostgreSQL key-pair credential '{credential_secret_name}': {exc}") from exc


def create_database_connection(
    driver: str,
    user: str,
    password: Optional[str],
    host: str,
    port: Optional[int],
    database: str,
    query_driver: Optional[Union[str, Dict[str, str]]] = None,
    connect_args: Optional[Dict[str, Any]] = None,
):
    """Helper function to create database connection URL and engine consistently"""
    # Build common URL parameters
    url_params = {
        "drivername": driver,
        "username": user,
        "host": host,
    }
    # Databricks carries its catalog and schema in the official dialect query
    # parameters. Treating the catalog as a conventional URL database path
    # produces a different connection shape from the runtime adapter.
    if driver != "databricks":
        url_params["database"] = database
    if password is not None:
        url_params["password"] = password
    if port is not None:
        url_params["port"] = port

    # Add query parameters if needed
    query_params = _parse_query_params(query_driver)
    if query_params:
        url_params["query"] = query_params

    db_url = URL.create(**url_params)
    engine_kwargs = {"connect_args": connect_args} if connect_args else {}
    # MySQL TIME (review b6 N-8): this engine bypasses the adapter's configure_engine, so PyMySQL's
    # default timedelta encoder applies and a negative TIME bind is sent as wrong text.
    # No timedelta is bound through it today. This DAG cannot import datasurface, so before binding
    # a timedelta here, mirror datasurface.md.db.mysql.escape_mysql_timedelta and install it on each
    # connection's encoders, as MySQLDatabaseAdapter.configure_engine does.
    return create_engine(db_url, **engine_kwargs)


# Capture one complete publication for each outer parse/lifecycle operation.
# This template is self-contained: Airflow does not import the DataSurface wheel.
from contextvars import ContextVar
from functools import wraps

_publication_snapshot = ContextVar('datasurface_dag_publication', default=None)
_publication_depth = ContextVar('datasurface_dag_publication_depth', default=0)


def _with_dag_publication(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        depth = _publication_depth.get()
        depth_token = _publication_depth.set(depth + 1)
        snapshot_token = _publication_snapshot.set(None) if depth == 0 else None
        try:
            return function(*args, **kwargs)
        finally:
            if snapshot_token is not None:
                _publication_snapshot.reset(snapshot_token)
            _publication_depth.reset(depth_token)
    return wrapped


def _read_dag_publication(engine):
    captured = _publication_snapshot.get()
    if captured is not None:
        return captured
    table_name = 'ds_ctl_demo_psp.factory_dags'
    # Publication reads must not commit a transaction: Databricks may execute
    # SELECT without opening one and rejects COMMIT with NO_ACTIVE_TRANSACTION.
    with engine.connect() as connection:
        rows = connection.execute(text(f"""
            SELECT {CONTROL_COL_CONFIG_JSON} FROM {table_name}
            WHERE {CONTROL_COL_DAG_ID} = :publication_key AND {CONTROL_COL_STATUS} = 'publication'
        """), {'publication_key': '__datasurface_configuration_snapshot_v1__'}).fetchall()
    if len(rows) != 1:
        raise RuntimeError('No unique complete DAG publication; run model merge before loading dynamic DAGs')
    payload = rows[0][0]
    if not isinstance(payload, str) or len(payload.encode('utf-8')) > 16 * 1024 * 1024:
        raise RuntimeError('Invalid or oversized DAG publication')
    snapshot = json.loads(payload)
    if not isinstance(snapshot, dict) or snapshot.get('schema_version') != 1 or not isinstance(snapshot.get('tables'), dict):
        raise RuntimeError('Invalid DAG publication schema')
    required = ('ds_ctl_demo_psp.factory_dags', 'ds_ctl_demo_psp.cqrs_dags', 'ds_ctl_demo_psp.dc_reconcile_dags')
    if any(name not in snapshot['tables'] for name in required):
        raise RuntimeError('Incomplete DAG publication families')
    for rows in snapshot['tables'].values():
        if not isinstance(rows, list):
            raise RuntimeError('Invalid DAG publication rows')
        seen = set()
        for row in rows:
            if (not isinstance(row, dict) or not isinstance(row.get('dag_id'), str)
                    or row['dag_id'] in seen or not isinstance(row.get('dag_hash'), int)
                    or not isinstance(row.get('config_json'), str)
                    or not isinstance(json.loads(row['config_json']), dict)):
                raise RuntimeError('Invalid DAG publication row')
            seen.add(row['dag_id'])
    for row in snapshot['tables']['ds_ctl_demo_psp.factory_dags']:
        config = json.loads(row['config_json'])
        for field in ('phys_dag_table_name', 'phys_datatransformer_table_name'):
            if config.get(field) not in snapshot['tables']:
                raise RuntimeError('Missing published platform configuration family')
    _publication_snapshot.set(snapshot)
    return snapshot


def _publication_rows(engine, table_name, *, sharded=True):
    snapshot = _read_dag_publication(engine)
    return [(row['dag_id'], row['config_json']) for row in snapshot['tables'][table_name]
            if row.get('status') == 'active' and (not sharded or _num_shards <= 1 or row['dag_hash'] % _num_shards == _shard_number)]


def _publication_one(engine, table_name, dag_id):
    return next(((config,) for identifier, config in _publication_rows(engine, table_name, sharded=False) if identifier == dag_id), None)


def _publication_platform_config(engine, config):
    # A scheduled factory callable can carry its parse-time config into a later
    # run. Pair child rows with the parent from this operation's captured snapshot.
    for _, candidate in _publication_rows(engine, 'ds_ctl_demo_psp.factory_dags', sharded=False):
        current = json.loads(candidate)
        if current.get('original_platform_name') == config.get('original_platform_name'):
            return current
    raise RuntimeError('Platform configuration is absent from the captured DAG publication')


def fetch_rows(engine, sql: str, attempts: int = 3, backoff_seconds: float = 2.0):
    """Read rows using a simple text SQL statement within a transaction.

    Retries on transient failures (e.g. login/connect timeout when the merge DB gateway is busy
    under high ingestion concurrency). Without this, a single read timeout surfaces as an empty
    config set, which makes the factory remove every dynamic DAG (drop to 1) until the next run
    reconnects. Re-raises after exhausting attempts so callers preserve the existing DAGs rather
    than treating a failed read as 'no active configs'.
    """
    import time as _time
    if attempts < 1:
        # Guard the degenerate case: with attempts < 1 the loop never runs and `raise last_exc`
        # would `raise None` -> TypeError, masking the real misconfiguration.
        raise ValueError(f"fetch_rows requires attempts >= 1, got {attempts}")
    last_exc = None
    for attempt in range(1, attempts + 1):
        try:
            with engine.connect() as connection:
                result = connection.execute(text(sql))
                return list(result.fetchall())
        except Exception as e:
            last_exc = e
            _logger.warning(f"fetch_rows attempt {attempt}/{attempts} failed: {e}")
            if attempt < attempts:
                _time.sleep(backoff_seconds * attempt)
    raise last_exc


def map_rows_to_dags(rows, row_to_id_and_dag):
    """Map database rows to a dict of {dag_id: dag_object}.
    
    Individual row failures (e.g., missing K8s secret) are logged and skipped,
    allowing other DAGs to continue loading. This prevents one misconfigured
    DAG from breaking all DAGs of that type.
    """
    desired = {}
    for row in rows:
        try:
            dag_id, dag_obj = row_to_id_and_dag(row)
            desired[dag_id] = dag_obj
        except Exception as e:
            # Log the error but continue processing other rows
            # row[0] is typically the dag_id or primary key
            row_id = row[0] if row else 'unknown'
            print(f"⚠️  Error creating DAG for row '{row_id}': {e}")
            _logger.error(f"Failed to create DAG for row '{row_id}': {e}")
    return desired


def sync_dag_lifecycle(existing_dags: dict, desired_dags: dict, logger):
    """Create/update/remove DAGs in globals() to match desired set, with logging."""
    existing_ids = set(existing_dags.keys())
    desired_ids = set(desired_dags.keys())
    to_create = desired_ids - existing_ids
    to_remove = existing_ids - desired_ids
    to_update = desired_ids & existing_ids

    removed, created, updated = [], [], []

    if to_remove:
        logger("🗑️  REMOVING OBSOLETE DAGs:")
        for dag_id in sorted(to_remove):
            if dag_id in globals():
                del globals()[dag_id]
                removed.append(dag_id)
                logger(f"   🗑️  REMOVED: {dag_id}")

    if to_create:
        logger("🆕 CREATING NEW DAGs:")
        for dag_id in sorted(to_create):
            globals()[dag_id] = desired_dags[dag_id]
            created.append(dag_id)
            logger(f"   ✅ CREATED: {dag_id}")

    if to_update:
        logger("🔄 UPDATING EXISTING DAGs:")
        for dag_id in sorted(to_update):
            globals()[dag_id] = desired_dags[dag_id]
            updated.append(dag_id)
            logger(f"   🔄 UPDATED: {dag_id}")

    return f"-{len(removed)} +{len(created)} ~{len(updated)} = {len(desired_dags)}"


def build_merge_engine_from_env(config: PlatformConfig):
    """Create a DB engine from merge config using secret_manager. Returns engine or None if creds missing."""
    try:
        return build_merge_engine_from_env_template(
            credential_secret_name=config['merge_db_credential_secret_name'],
            credential_secret_type=config['merge_db_credential_secret_type'],
            driver=config['merge_db_driver'],
            host=config['merge_db_hostname'],
            port=config['merge_db_port'],
            database=config['merge_db_database'],
            query_driver=config.get('merge_db_query', None),
            connect_args=config.get('merge_db_connect_args', MERGE_DB_CONNECT_ARGS),
        )
    except Exception:
        return None


def build_merge_engine_from_env_template(
    credential_secret_name: str,
    credential_secret_type: str,
    driver: str,
    host: str,
    port: Optional[int],
    database: str,
    query_driver,
    connect_args: Optional[Dict[str, Any]] = None,
):
    """Top-level helper for template-driven params. Builds and returns a SQLAlchemy engine.
    Raises Exception on failure or unsupported credential type.
    Supported types: USER_PASSWORD, PRIVATE_KEY_AUTH, and Databricks API_TOKEN.
    """
    # Normalize query_driver coming from template (could be 'None' string)
    qd = None if (query_driver in (None, '', 'None')) else query_driver
    model_connect_args = dict(
        MERGE_DB_CONNECT_ARGS if connect_args is None else connect_args
    )
    if credential_secret_type == 'USER_PASSWORD':
        user, password = secret_manager.getUserPassword(credential_secret_name)
        connection_kwargs = dict(
            driver=driver,
            user=user,
            password=password,
            host=host,
            port=port,
            database=database,
            query_driver=qd,
        )
        if model_connect_args:
            connection_kwargs['connect_args'] = model_connect_args
        return create_database_connection(**connection_kwargs)
    if credential_secret_type == 'PRIVATE_KEY_AUTH':
        user, private_key, passphrase = secret_manager.getPrivateKeyAuth(credential_secret_name)
        private_key_connect_args = dict(model_connect_args)
        ssl_directory: Optional[str] = None
        dialect = str(driver).partition('+')[0]
        if dialect == 'postgresql':
            # PostgreSQL key-pair login is TLS client-certificate auth: it needs this
            # credential's CLIENT_CERT / CA_CERT, not the Snowflake DER private_key argument.
            ssl_connect_args, ssl_directory = _postgres_keypair_connect_args(
                credential_secret_name, private_key, passphrase)
            private_key_connect_args.update(ssl_connect_args)
        elif dialect == 'mysql':
            # MySQL X.509 client-certificate login, with the server certificate verified.
            client_cert, ca_cert = secret_manager.getPrivateKeyAuthTlsMaterial(credential_secret_name)
            try:
                mysql_connect_args, ssl_directory = build_mysql_keypair_connect_args(
                    private_key, client_cert_content=client_cert, ca_cert_content=ca_cert,
                    passphrase=passphrase)
            except ValueError as exc:
                raise ValueError(f"MySQL key-pair credential '{credential_secret_name}': {exc}") from exc
            private_key_connect_args.update(mysql_connect_args)
        elif dialect == 'snowflake':
            private_key_connect_args.update(
                _private_key_connect_args(private_key, passphrase)
            )
        else:
            raise Exception(
                f"PRIVATE_KEY_AUTH merge DB authentication is not supported for driver {driver!r}"
            )
        try:
            engine = create_database_connection(
                driver=driver,
                user=user,
                password=None,
                host=host,
                port=port,
                database=database,
                query_driver=qd,
                connect_args=private_key_connect_args,
            )
        except BaseException:
            if ssl_directory is not None:
                import shutil
                shutil.rmtree(ssl_directory, ignore_errors=True)
            raise
        if ssl_directory is not None:
            import shutil
            from sqlalchemy import event
            event.listen(
                engine, 'engine_disposed',
                lambda _engine: shutil.rmtree(ssl_directory, ignore_errors=True),
            )
        return engine
    if credential_secret_type == 'API_TOKEN':
        if driver != 'databricks':
            raise Exception(
                "API_TOKEN merge DB authentication is supported only for Databricks"
            )
        token = secret_manager.getPATSecret(credential_secret_name)
        connection_kwargs = dict(
            driver=driver,
            user='token',
            password=token,
            host=host,
            port=port,
            database=database,
            query_driver=qd,
        )
        if model_connect_args:
            connection_kwargs['connect_args'] = model_connect_args
        return create_database_connection(**connection_kwargs)
    # API_KEY_PAIR is not applicable for SQLAlchemy DB auth here.
    raise Exception(f"Unsupported credential type for merge DB engine: {credential_secret_type}")


def build_common_env_vars(platform_config: PlatformConfig):
    """Env vars for ingestion pods: merge, platform git, and event publish.

    DataTransformer user-code pods do not use this helper. They receive only
    the credentials their transformer declared. The merge token is mounted into
    a DT job pod only when that pod is the Java-on-Databricks launcher, and that
    mount is assembled separately from this helper.
    """
    base = [
        k8s.V1EnvVar(name='DATASURFACE_PLATFORM_NAME', value=platform_config['original_platform_name']),
        k8s.V1EnvVar(name='DATASURFACE_NAMESPACE', value=platform_config['namespace_name']),
    ]
    base.extend(build_safe_model_loader_env_vars(platform_config))
    # Merge credential
    base.extend(secret_manager.getCredential(
        platform_config['merge_db_credential_secret_name'],
        platform_config['merge_db_credential_secret_type']
    ))
    # Git credential
    base.extend(secret_manager.getCredential(
        platform_config['git_credential_secret_name'],
        platform_config['git_credential_secret_type']
    ))
    if platform_config.get('git_ca_credential_secret_name') and platform_config.get('git_ca_credential_secret_type'):
        base.extend(secret_manager.getCredential(
            platform_config['git_ca_credential_secret_name'],
            platform_config['git_ca_credential_secret_type']
        ))
    # Event publish credential (for Kafka event publishing)
    if platform_config.get('event_publish_credential_secret_name'):
        base.extend(secret_manager.getCredential(
            platform_config['event_publish_credential_secret_name'],
            platform_config['event_publish_credential_secret_type']
        ))
    if platform_config.get('event_publish_ca_credential_secret_name'):
        base.extend(secret_manager.getCredential(
            platform_config['event_publish_ca_credential_secret_name'],
            platform_config['event_publish_ca_credential_secret_type']
        ))
    # Bulk object storage writer credential (for Parquet-on-S3 bulk staging)
    if platform_config.get('bulk_object_storage_credential_secret_name'):
        base.extend(secret_manager.getCredential(
            platform_config['bulk_object_storage_credential_secret_name'],
            platform_config['bulk_object_storage_credential_secret_type']
        ))
    if platform_config.get('bulk_encryption_credential_secret_name'):
        base.extend(secret_manager.getCredential(
            platform_config['bulk_encryption_credential_secret_name'],
            platform_config['bulk_encryption_credential_secret_type']
        ))
    # OpenTelemetry OTLP configuration
    base.extend(build_otlp_env_vars(platform_config))
    return base


def maybe_add_source_db_env(env_vars, platform_config: PlatformConfig, stream_config: StreamConfig):
    """Add source credential env vars for ingestion jobs when distinct from the merge store."""
    if (stream_config.get('ingestion_type') == 'sql_source' and
        stream_config.get('source_credential_secret_name') and
        stream_config['source_credential_secret_name'] != platform_config['merge_db_credential_secret_name']):
        env_vars.extend(secret_manager.getCredential(
            stream_config['source_credential_secret_name'],
            stream_config['source_credential_secret_type']
        ))
    root_name = stream_config.get('oracle_root_credential_secret_name')
    root_type = stream_config.get('oracle_root_credential_secret_type')
    if root_name and root_type:
        env_vars.extend(secret_manager.getCredential(root_name, root_type))
    # DB2 for i bank-level detokenisation credential, separate from the system CDC credential.
    detok_name = stream_config.get('source_detokenisation_credential_secret_name')
    detok_type = stream_config.get('source_detokenisation_credential_secret_type')
    if (detok_name and detok_type
            and detok_name != stream_config.get('source_credential_secret_name')
            and detok_name != platform_config.get('merge_db_credential_secret_name')):
        env_vars.extend(secret_manager.getCredential(detok_name, detok_type))
    # SFTP source host-key credential (CA_CERT_BUNDLE): inject <cred>_CA_CERT so runtime host-key
    # verification can read the pinned key. Independent of the auth credential above.
    hostkey_name = stream_config.get('source_hostkey_credential_secret_name')
    hostkey_type = stream_config.get('source_hostkey_credential_secret_type')
    if hostkey_name and hostkey_type:
        env_vars.extend(secret_manager.getCredential(hostkey_name, hostkey_type))
    # Kafka broker CA credential (CA_CERT_BUNDLE): independent of the client
    # auth credential and required by SASL_SSL/mTLS server verification.
    ca_name = stream_config.get('source_ca_credential_secret_name')
    ca_type = stream_config.get('source_ca_credential_secret_type')
    if ca_name and ca_type:
        env_vars.extend(secret_manager.getCredential(ca_name, ca_type))
    # Debezium Schema Registry basic-auth credential, separate from the Kafka credential.
    registry_name = stream_config.get('source_schema_registry_credential_secret_name')
    registry_type = stream_config.get('source_schema_registry_credential_secret_type')
    if registry_name and registry_type:
        env_vars.extend(secret_manager.getCredential(registry_name, registry_type))
    # OpenPGP file-feed keys are separate from the source-auth credential. The
    # passphrase secret key is optional; a missing key is an empty passphrase.
    openpgp_name = stream_config.get('source_openpgp_credential_secret_name')
    openpgp_type = stream_config.get('source_openpgp_credential_secret_type')
    if openpgp_name and openpgp_type:
        env_vars.extend(secret_manager.getCredential(openpgp_name, openpgp_type))
    sender_name = stream_config.get('source_openpgp_sender_credential_secret_name')
    sender_type = stream_config.get('source_openpgp_sender_credential_secret_type')
    if sender_name and sender_type:
        env_vars.extend(secret_manager.getCredential(sender_name, sender_type))
    for probe_entry in stream_config.get('detokenisation_probe_credentials') or []:
        probe_name = probe_entry.get('secret_name')
        probe_type = probe_entry.get('secret_type')
        if probe_name and probe_type:
            env_vars.extend(secret_manager.getCredential(probe_name, probe_type))



def git_cache_mounts(enabled: bool):
    """Return the read-only compiled-model volume for runtime pods.

    Owner design (0925-GIT-CACHE-RW-MOUNTS, 2026-09-25; updated by the Ring 1 ruling same day):
    model/ writers are model-plan and ring1 (both load repository eco.py) -- the only two cloners of
    the model source; every other consumer reads the compiled model model-merge published and
    never touches git-cache-pvc's model/ tree at all, so there is nothing to mount from that PVC
    here.
    Ingestion, DataTransformer, output-ingestion, CQRS, reconcile and freshness pods all get only
    this read-only compiled-model-cache mount. A DataTransformer job additionally mounts its own
    dt/<key> subPath of git-cache-pvc for its warm code-artifact cache -- that mount is built
    separately at its own call site, appended to what this helper returns, never shared here.
    """
    if not enabled:
        return [], []
    volumes = [
        k8s.V1Volume(
            name='compiled-model-cache',
            persistent_volume_claim=k8s.V1PersistentVolumeClaimVolumeSource(
                claim_name='git-cache-pvc-compiled-models'
            )
        ),
    ]
    mounts = [
        k8s.V1VolumeMount(
            name='compiled-model-cache',
            mount_path='/cache/git-cache-compiled-models',
            read_only=True
        ),
    ]
    return volumes, mounts


def pod_resources_from_limits(limits: dict, defaults: dict):
    """Create Kubernetes resource requirements from limits with fallback defaults."""
    req_mem = limits.get('requested_memory', defaults['requested_memory'])
    req_cpu = limits.get('requested_cpu', defaults['requested_cpu'])
    lim_mem = limits.get('limits_memory', defaults['limits_memory'])
    lim_cpu = limits.get('limits_cpu', defaults['limits_cpu'])
    return k8s.V1ResourceRequirements(
        requests={'memory': req_mem, 'cpu': req_cpu},
        limits={'memory': lim_mem, 'cpu': lim_cpu}
    )


# Upper bound on a single job-pod task. A pod that hangs (stuck DB query, network stall, wedged
# file/Kafka read) would otherwise wedge a max_active_runs=1 stream forever — no failure, no alert.
# execution_timeout fails the Airflow TASK and ends the run, but on its own it does NOT recover the
# stream: delete_succeeded_pod keeps a pod that is still running, and a pod whose main thread is
# blocked keeps renewing its writer ownership from the heartbeat thread, so later runs are refused
# with "Another ingestion writer already owns stream". What ends that pod is the Kubernetes
# activeDeadlineSeconds read from the DAG config row (job_pod_active_deadline_seconds below, default
# execution_timeout + 10 minutes). Ownership is not released at the instant the pod dies: it frees up
# to about 5 minutes later, when the dead writer's Snowflake hybrid-table session hits its idle abort or
# its Kubernetes Lease expires, and runs in that window are still refused with "already owns". The next
# run after that resumes the batch. Batches are crash-resumable (committed per chunk), so this is a
# resume, never data loss.
# This finite timeout is the DEFAULT for EVERY pod. The one exception is the continuous low-latency
# ingestion/DT pod, which intentionally runs forever reloading model changes from the cache — a fixed
# timeout would kill it on a clock — so that pod (and only that pod) passes execution_timeout=None.
# Bounded scheduled pods (reconcile, CQRS) MUST keep this finite timeout even on a low-latency
# platform, otherwise a hung reconcile/CQRS pod wedges its DAG forever with no failure or alert.
JOB_EXECUTION_TIMEOUT = timedelta(hours=6)
LOW_LATENCY_CONTINUOUS_INGESTION = -1 > 0

# Kubernetes activeDeadlineSeconds backstop for bounded job pods. execution_timeout fails the Airflow
# task, but a pod whose main thread is wedged (e.g. blocked in a socket read) can keep running after
# that and keep renewing its stream's writer ownership. The kubelet enforces activeDeadlineSeconds on
# its own, with no RBAC for any DataSurface service account. The value is model-driven and travels in
# the per-DAG config JSON rows (PSP jobPodActiveDeadlineSeconds, per-stream ingestion hint override);
# it is never rendered statically here. A row written before the key existed falls back to
# execution_timeout + JOB_POD_ACTIVE_DEADLINE_FALLBACK_MARGIN; an explicit null disables it. A pod
# with execution_timeout=None (continuous low-latency) never gets a deadline.
JOB_POD_ACTIVE_DEADLINE_CONFIG_KEY = 'job_pod_active_deadline_seconds'
JOB_POD_ACTIVE_DEADLINE_FALLBACK_MARGIN = timedelta(minutes=10)


def job_pod_active_deadline_seconds(execution_timeout, *configs) -> Optional[int]:
    """Resolve a job pod's activeDeadlineSeconds from its DAG config rows, most specific first."""
    if execution_timeout is None:
        return None
    timeout_seconds = int(execution_timeout.total_seconds())
    fallback = timeout_seconds + int(JOB_POD_ACTIVE_DEADLINE_FALLBACK_MARGIN.total_seconds())
    for cfg in configs:
        if not isinstance(cfg, dict) or JOB_POD_ACTIVE_DEADLINE_CONFIG_KEY not in cfg:
            continue
        value = cfg[JOB_POD_ACTIVE_DEADLINE_CONFIG_KEY]
        if value is None:
            return None
        if type(value) is int and value > timeout_seconds:
            return value
        # Model lint rejects this; never let a bad row make the kubelet deadline fire before
        # Airflow's own execution_timeout.
        logging.getLogger(__name__).warning(
            "Ignoring invalid %s=%r (must be an int > execution_timeout %ss); using %ss",
            JOB_POD_ACTIVE_DEADLINE_CONFIG_KEY, value, timeout_seconds, fallback)
        return fallback
    return fallback


# cr-F4 (ruling C): automatic retry of classified-transient job failures only.
# The job exits with DATASURFACE_TRANSIENT_EXIT_CODE only for failures where it could not use a
# database connection (datasurface.platforms.common.job_exit_codes). A pod that never started its
# job container (unschedulable, image pull, pod-create API failure) ran no job code, so it also
# retries. Every other failure raises AirflowFailException, so a data or validation failure is
# never retried. The value must equal TRANSIENT_FAILURE_EXIT_CODE (pinned by
# test_transient_job_retry). DAG default_args keep retries=0 for every other task.
DATASURFACE_TRANSIENT_EXIT_CODE = 75
DATASURFACE_TRANSIENT_JOB_RETRIES = 1
DATASURFACE_TRANSIENT_RETRY_DELAY = timedelta(minutes=2)
_DS_JOB_CONTAINER_NAME = 'base'


def classify_job_pod_failure(remote_pod) -> str:
    """Classify a failed job pod: 'transient', 'never_started', or 'permanent'."""
    if remote_pod is None:
        return 'never_started'
    statuses = getattr(getattr(remote_pod, 'status', None), 'container_statuses', None) or []
    for status in statuses:
        if getattr(status, 'name', None) != _DS_JOB_CONTAINER_NAME:
            continue
        state = getattr(status, 'state', None)
        terminated = getattr(state, 'terminated', None)
        if terminated is None:
            terminated = getattr(getattr(status, 'last_state', None), 'terminated', None)
        if terminated is not None:
            if getattr(terminated, 'exit_code', None) == DATASURFACE_TRANSIENT_EXIT_CODE:
                return 'transient'
            return 'permanent'
        if getattr(state, 'running', None) is not None:
            # Still running (e.g. killed by execution_timeout): job code ran; not proven transient.
            return 'permanent'
        return 'never_started'
    return 'never_started'


def _ds_airflow_fail_exception():
    try:
        from airflow.sdk.exceptions import AirflowFailException
    except ImportError:  # pragma: no cover - older Airflow layouts
        from airflow.exceptions import AirflowFailException
    return AirflowFailException


class DataSurfaceJobPodOperator(KubernetesPodOperator):
    """KubernetesPodOperator for DataSurface job pods that retries only transient failures."""

    def _ds_reset_failure_class(self) -> None:
        self._ds_failure_class = None
        self._ds_pod_started = False

    def await_pod_start(self, pod, *args, **kwargs):
        result = super().await_pod_start(pod, *args, **kwargs)
        # Reaching here means the pod left Pending, so the job container ran.
        self._ds_pod_started = True
        return result

    def _ds_current_pod(self, pod, remote_pod):
        # Sets _ds_pod_reread: only a state re-read here is current evidence of what the pod did.
        self._ds_pod_reread = False
        # KPO execute_sync takes remote_pod right after creating the pod (phase Pending, no
        # container statuses) and refreshes it only after extract_xcom. Any failure in between,
        # e.g. the pod being deleted mid-run so the xcom sidecar read fails, reaches cleanup()
        # with that creation-time snapshot. Re-read the pod so the classification sees the state
        # the job container really ended in.
        if pod is None or getattr(self, 'pod_manager', None) is None:
            return remote_pod
        try:
            current = self.pod_manager.read_pod(pod)
        except Exception as exc:  # pod already gone, API error: fall back to the snapshot
            # API exception text can contain response headers and body data.
            status = getattr(exc, 'status', None)
            logging.getLogger(__name__).info(
                "DataSurface job task %s: could not re-read pod for failure classification (%s, status=%s)",
                getattr(self, 'task_id', '?'), type(exc).__name__,
                status if isinstance(status, int) else None)
            return remote_pod
        if current is None:
            return remote_pod
        self._ds_pod_reread = True
        return current

    def cleanup(self, pod, remote_pod, *args, **kwargs):
        failure_class = classify_job_pod_failure(self._ds_current_pod(pod, remote_pod))
        if failure_class == 'never_started' and getattr(self, '_ds_pod_started', False):
            # The pod got past Pending, so job code ran: a mid-run kill or deletion is not a
            # never-started pod and must not be retried as one.
            failure_class = 'permanent'
        elif failure_class == 'never_started' and pod is not None and not getattr(self, '_ds_pod_reread', False):
            # 1118-POD-UNKNOWN-START-RETRY: the pod was created, the start watch never saw it run
            # and the re-read failed, so only the creation-time snapshot is left. It proves
            # nothing about whether the job container ran; do not retry what may have run.
            failure_class = 'unknown'
        self._ds_failure_class = failure_class
        return super().cleanup(pod, remote_pod, *args, **kwargs)

    def _ds_retry_decision(self, exc: Exception) -> Exception:
        fail_exception = _ds_airflow_fail_exception()
        if isinstance(exc, fail_exception):
            return exc
        failure_class = getattr(self, '_ds_failure_class', None)
        if failure_class in ('transient', 'never_started'):
            logging.getLogger(__name__).warning(
                "DataSurface job task %s failed with a %s failure; Airflow may retry it",
                getattr(self, 'task_id', '?'), failure_class)
            return exc
        terminal = fail_exception(
            f"DataSurface job failed with a non-transient failure ({failure_class or 'unclassified'}); "
            f"not retrying. Cause: {exc}")
        terminal.__cause__ = exc
        return terminal

    def execute(self, context):
        self._ds_reset_failure_class()
        try:
            return super().execute(context)
        except Exception as exc:
            raise self._ds_retry_decision(exc)

    def trigger_reentry(self, context, event):
        try:
            return super().trigger_reentry(context, event)
        except Exception as exc:
            raise self._ds_retry_decision(exc)


def build_pod_operator(
    *,
    task_id: str,
    name: str,
    namespace: str,
    image: str,
    cmds,
    arguments,
    env_vars,
    image_pull_policy: Optional[str],
    volumes,
    volume_mounts,
    resources,
    dag: DAG,
    workload_type: str,
    labels: Optional[Dict[str, str]] = None,
    annotations: Optional[Dict[str, str]] = None,
    priority_weight: int = 0,
    weight_rule: str = 'absolute',
    trigger_rule: Optional[str] = None,
    do_xcom_push: bool = False,
    deferrable: bool = False,
    execution_timeout=JOB_EXECUTION_TIMEOUT,
    active_deadline_seconds: Optional[int] = None,
    service_account_name: Optional[str] = None,
    automount_service_account_token: bool = False,
    inlets=None,
    outlets=None,
    transient_retry: bool = False,
    safe_loader: bool = False,
    pre_execute=None,
    git_ca_secret_names: Optional[List[Optional[str]]] = None,
    git_ca_init_image: Optional[str] = None,
    git_ca_git_only: bool = False,
):
    """Create a KubernetesPodOperator with shared defaults applied.

    transient_retry=True (ingestion job pods only) builds a DataSurfaceJobPodOperator with
    DATASURFACE_TRANSIENT_JOB_RETRIES retries that apply only to classified-transient failures.
    
    Airflow 3.x Notes:
    - is_delete_operator_pod is deprecated, use on_finish_action instead
    - on_finish_action="delete_succeeded_pod" retains failed pods so their init-
      container logs and termination state remain available for diagnosis.
    - log_events_on_failure=True captures K8s events when pod fails
    """
    kwargs = {
        'task_id': task_id,
        'name': name,
        'namespace': namespace,
        'image': image,
        'cmds': cmds,
        'arguments': arguments,
        'env_vars': env_vars,  # type: ignore
        'image_pull_policy': image_pull_policy,
        'image_pull_secrets': DATASURFACE_IMAGE_PULL_SECRETS,
        'volumes': volumes,
        'volume_mounts': volume_mounts,
        'get_logs': True,
        'startup_timeout_seconds': POD_STARTUP_TIMEOUT_SECONDS,
        'do_xcom_push': do_xcom_push,
        'deferrable': deferrable,
        'container_resources': resources,
        # Airflow 3.x: retain failed pods for init-container logs and termination state,
        # while still garbage-collecting successful high-frequency task pods.
        'on_finish_action': "delete_succeeded_pod",
        # Log K8s events when pod fails - helps debug container startup issues
        'log_events_on_failure': True,
        # Finite per-task timeout: a hung pod's task fails and frees the max_active_runs=1 slot. It does
        # not stop the pod; the config-driven active_deadline_seconds does (see JOB_EXECUTION_TIMEOUT).
        # Defaults finite; the continuous low-latency ingestion pod overrides to None (see caller).
        'execution_timeout': execution_timeout,
        'dag': dag,
        'priority_weight': priority_weight,
        'weight_rule': weight_rule,
        # User/model code has no Kubernetes API dependency. Lease-aware writer
        # jobs opt in explicitly at their call sites below (0721-YCP-4).
        'automount_service_account_token': automount_service_account_token,
        'security_context': DATASURFACE_POD_SECURITY_CONTEXT,
        'container_security_context': DATASURFACE_CONTAINER_SECURITY_CONTEXT,
    }
    # Every DataSurface pod carries one allocation class. Callers may add a
    # stream identity, but cannot replace the workload class accidentally.
    merged_labels = dict(labels or {})
    merged_labels['datasurface.io/workload-type'] = workload_type
    kwargs['labels'] = merged_labels
    if annotations:
        kwargs['annotations'] = annotations
    if service_account_name is not None:
        kwargs['service_account_name'] = service_account_name
    if active_deadline_seconds is not None:
        kwargs['active_deadline_seconds'] = active_deadline_seconds
    if inlets:
        kwargs['inlets'] = inlets
    if outlets:
        kwargs['outlets'] = outlets
    
    # Only add trigger_rule if it's not None
    if trigger_rule is not None:
        kwargs['trigger_rule'] = trigger_rule
    # Runs in the Airflow worker, before the pod starts. Used to skip a task whose
    # trigger rule had to be all_done because Airflow 3.3 has no "all done and one failed".
    if pre_execute is not None:
        kwargs['pre_execute'] = pre_execute
    if safe_loader:
        scratch_volumes, scratch_mounts = safe_loader_scratch('sl-' + task_id.replace('_', '-'))
        volumes = list(volumes or []) + scratch_volumes
        volume_mounts = list(volume_mounts or []) + scratch_mounts
        kwargs['volumes'] = volumes
        kwargs['volume_mounts'] = volume_mounts
        kwargs['env_vars'] = _with_safe_loader_home(list(env_vars or []))
        kwargs['container_security_context'] = DATASURFACE_SAFE_LOADER_CONTAINER_SECURITY_CONTEXT

    ca_init = []
    if git_ca_secret_names:
        ca_volumes, ca_mounts, ca_env, ca_init = git_ca_pod_parts(
            git_ca_secret_names, git_ca_init_image or image, git_only=git_ca_git_only,
        )
        if ca_volumes:
            volumes = list(kwargs.get('volumes') or []) + ca_volumes
            volume_mounts = list(kwargs.get('volume_mounts') or []) + ca_mounts
            kwargs['volumes'] = volumes
            kwargs['volume_mounts'] = volume_mounts
            kwargs['env_vars'] = list(kwargs.get('env_vars') or []) + ca_env

    # #776: a pod that subPath-mounts a cache PVC creates its subPath unprivileged first.
    subpath_init = cache_subpath_init_containers(volumes, volume_mounts)
    all_init = list(subpath_init) + list(ca_init)
    if all_init:
        kwargs['init_containers'] = all_init

    if transient_retry:
        kwargs['retries'] = DATASURFACE_TRANSIENT_JOB_RETRIES
        kwargs['retry_delay'] = DATASURFACE_TRANSIENT_RETRY_DELAY
        return DataSurfaceJobPodOperator(**kwargs)
    return KubernetesPodOperator(**kwargs)

# Task log helpers used by determine_next_action in both DAG types
def _attempt_log_number(file_name: str) -> int:
    """Return the Airflow attempt number for an attempt=N.log file."""
    try:
        return int(file_name.removeprefix('attempt=').removesuffix('.log'))
    except ValueError:
        return -1


def read_latest_task_log(dag_id: str, run_id: str, task_id: str):
    """Return the content of the latest attempt log for a given task, or None if not found."""
    import os
    log_dir = f"/opt/airflow/logs/dag_id={dag_id}/run_id={run_id}/task_id={task_id}"
    if not os.path.exists(log_dir):
        return None
    try:
        attempt_files = [f for f in os.listdir(log_dir) if f.startswith('attempt=') and f.endswith('.log')]
        log_file = None
        if attempt_files:
            log_file = os.path.join(log_dir, max(attempt_files, key=_attempt_log_number))
        else:
            # Fallback to attempt=1.log if present
            fallback = os.path.join(log_dir, 'attempt=1.log')
            if os.path.exists(fallback):
                log_file = fallback
        if log_file and os.path.exists(log_file):
            with open(log_file, 'r') as f:
                return f.read()
    except Exception:
        return None
    return None


def _get_task_instance_state(dag_id: str, run_id: str, task_id: str):
    """Return the current Airflow state for a task instance, or None if it is missing."""
    try:
        from airflow.models.taskinstance import TaskInstance
        from airflow.utils.session import create_session
        with create_session() as session:
            row = (
                session.query(TaskInstance.state)
                .filter(
                    TaskInstance.dag_id == dag_id,
                    TaskInstance.run_id == run_id,
                    TaskInstance.task_id == task_id,
                )
                .one_or_none()
            )
            return row[0] if row else None
    except Exception:
        return None


# The result code a gated preload-dt-batch returns when its input-triggered DataTransformer is no longer due: a clean
# stop, with no batch allocated and no user code to run. This DAG cannot import datasurface, so this copy MUST equal
# datasurface.platforms.common.dt_input_trigger.DT_PRELOAD_NOT_DUE_RESULT_CODE (a test pins the two together).
DT_PRELOAD_NOT_DUE_RESULT_CODE = 2
# conf['triggered_by'] of a DataTransformer DAG run the input-trigger evaluator started; only those runs are gated.
# MUST equal datasurface.platforms.common.dt_input_trigger.DT_INPUT_EVALUATOR_TRIGGERED_BY.
DT_INPUT_EVALUATOR_TRIGGERED_BY = 'input_evaluator'
# Back-off constants duplicated from datasurface.platforms.common.dt_input_trigger (this DAG cannot
# import datasurface). A unit test pins these to the Python module.
DT_TRIGGER_BACKOFF_BASE_SECONDS = 60
DT_TRIGGER_BACKOFF_CAP_SECONDS = 60 * 60
DT_ATTEMPT_ENDED_VARIABLE_PREFIX = 'datasurface_dt_attempt_ended__'


def dt_trigger_retry_backoff_seconds(failed_attempts: int) -> int:
    """Seconds to wait after a failed attempt before redispatching; mirrors dt_trigger_retry_backoff."""
    if failed_attempts <= 0:
        return 0
    # Cap the exponent so 2**n cannot overflow for huge attempt counts (same as the Python helper).
    max_exp = 0
    while DT_TRIGGER_BACKOFF_BASE_SECONDS * (2 ** max_exp) < DT_TRIGGER_BACKOFF_CAP_SECONDS:
        max_exp += 1
    exp = min(failed_attempts - 1, max_exp)
    return min(DT_TRIGGER_BACKOFF_BASE_SECONDS * (2 ** exp), DT_TRIGGER_BACKOFF_CAP_SECONDS)


def dt_attempt_ended_variable_key(dag_id: str) -> str:
    return f"{DT_ATTEMPT_ENDED_VARIABLE_PREFIX}{dag_id}"


def clear_dt_attempt_ended_after_success(ti, dag_id: str) -> None:
    """A DataTransformer run that ended green past the preload's NOT_DUE exit ran the DataTransformer, so the failure
    the attempt-end Variable records is over: delete it. select_dispatchable_workspaces holds a due DT with no attempt
    record for the minimum back-off from that Variable, which must not delay new inputs after a recovery. A NOT_DUE
    run did no work and leaves the Variable alone. A failure here is logged, never raised: the run already succeeded,
    and a stale Variable only holds the DT until one back-off interval from the failure has passed."""
    if get_result_code_from_xcom(ti, 'preload_dt_batch_job') == DT_PRELOAD_NOT_DUE_RESULT_CODE:
        return
    key = dt_attempt_ended_variable_key(dag_id)
    try:
        if Variable.get(key, default=None) is not None:
            Variable.delete(key)
    except Exception as clear_err:
        _logger.warning(f"Could not clear DT attempt end Variable for {dag_id}: {clear_err}")


def dag_run_conf(dag_run) -> dict:
    """A DAG run's conf as a dict: Airflow 3 gives a run started without conf None."""
    conf = getattr(dag_run, 'conf', None)
    return conf if isinstance(conf, dict) else {}


def choose_next_action_from_result_code(code, strict: bool):
    """Map a DATASURFACE result code to the next branch action.
    1 -> reschedule_immediately (KEEP_WORKING), 0 -> wait_for_trigger (DONE),
    anything else -> error (strict) or wait_for_trigger."""
    if code == 1:
        return 'reschedule_immediately'
    if code == 0:
        return 'wait_for_trigger'
    if strict:
        raise Exception(f"Job failed with result code {code} - manual intervention required")
    return 'wait_for_trigger'


def get_result_code_from_payload(value):
    """Return a validated integer result code from a job-result value, or None."""
    if isinstance(value, dict):
        value = value.get('result_code')
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


# Airflow 3.3 TriggerRule has no "finished, and at least one failed". all_done waits until
# every upstream is finished, including the launcher cleanup, and this check skips the
# publisher when none of them failed. one_failed is not used: it starts the publisher
# while a later launcher task is still running.
_DT_UPSTREAM_FAILURE_STATES = frozenset({'failed', 'upstream_failed'})
_DT_UPSTREAM_NON_FAILURE_STATES = frozenset({'success', 'skipped'})


def _task_state_name(state):
    """Return a lower-case Airflow state, or None when the state was not recorded."""
    value = getattr(state, 'value', state)
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text or text == 'none' or text.startswith('<'):
        return None
    return text


def _direct_upstream_task_ids(context):
    task = context.get('task')
    ids = getattr(task, 'upstream_task_ids', None)
    if ids:
        return [str(task_id) for task_id in ids]
    return [str(getattr(item, 'task_id', item)) for item in (getattr(task, 'upstream', None) or [])]


def _upstream_task_states(context, task_ids):
    """States of the direct upstream tasks, preferring the dag run's own instances."""
    dag_run = context.get('dag_run')
    by_id = {}
    listed = getattr(dag_run, 'get_task_instances', None)
    if callable(listed):
        try:
            instances = listed() or []
        except Exception as error:
            _logger.warning(
                "Could not list task instances for the DataTransformer failure check (%s)",
                type(error).__name__,
            )
            instances = []
        for item in instances:
            by_id[getattr(item, 'task_id', None)] = getattr(item, 'state', None)
    dag = context.get('dag')
    dag_id = getattr(dag, 'dag_id', None)
    run_id = getattr(dag_run, 'run_id', None)
    states = []
    for task_id in task_ids:
        named = _task_state_name(by_id.get(task_id))
        if named is None and dag_id and run_id:
            named = _task_state_name(_get_task_instance_state(dag_id, run_id, task_id))
        states.append(named)
    return states


def _upstream_counts_as_failed(state_name, ti, task_id):
    """True when this upstream failed, or its state is unknown and it did not publish success.

    Airflow 3 tasks cannot read the metadata database, so _get_task_instance_state is None.
    A pod that finished pushes result_code 0. A negative or missing code is not a success.
    """
    if state_name in _DT_UPSTREAM_FAILURE_STATES:
        return True
    if state_name in _DT_UPSTREAM_NON_FAILURE_STATES:
        return False
    code = get_result_code_from_xcom(ti, task_id)
    return code is None or code < 0


def _skip_dt_failure_publication(reason):
    try:
        from airflow.exceptions import AirflowSkipException
    except ImportError:
        class AirflowSkipException(Exception):
            pass
    raise AirflowSkipException(reason)


def get_preload_batch_id_from_xcom(ti, task_id='preload_dt_batch_job'):
    """Return the integer batch_id pushed by preload_dt_batch_job via XCom, or None."""
    try:
        value = ti.xcom_pull(task_ids=task_id, key='return_value')
    except Exception:
        return None
    if isinstance(value, dict):
        batch_id = value.get('batch_id')
        if isinstance(batch_id, int) and not isinstance(batch_id, bool) and batch_id > 0:
            return batch_id
    return None


def _bind_dt_failure_batch_id(context):
    """Bind publish_dt_failure_event to THIS run's preloaded batch_id (1118-DT-STALE-FAILURE-EVENT).

    The preload pod's XCom write is best-effort. Without its batch_id the publisher would read
    whichever batch the shared buffer holds, so it skips rather than publish unbound.
    """
    batch_id = get_preload_batch_id_from_xcom(context['ti'])
    if batch_id is None:
        _skip_dt_failure_publication(
            'preload_dt_batch_job published no batch_id; not publishing dt_failed for an unknown batch')
    task = context.get('task')
    arguments = getattr(task, 'arguments', None)
    if not isinstance(arguments, list):
        _skip_dt_failure_publication(
            'publish_dt_failure_event has no argument list to bind --batch-id to; not publishing dt_failed')
    cleaned = []
    idx = 0
    while idx < len(arguments):
        if arguments[idx] == '--batch-id':
            idx += 2
            continue
        cleaned.append(arguments[idx])
        idx += 1
    cleaned.extend(['--batch-id', str(batch_id)])
    arguments[:] = cleaned


def skip_publish_dt_failure_unless_gate_open(context):
    # all_failed also accepts upstream_failed. Only this run's successful, due
    # gate proves preload completed and the execution buffer belongs to this run.
    if context['ti'].xcom_pull(task_ids='input_trigger_gate', key='return_value') is not True:
        _skip_dt_failure_publication('DataTransformer execution gate did not open; not publishing dt_failed')
    _bind_dt_failure_batch_id(context)


def skip_publish_dt_failure_unless_upstream_failed(context):
    """all_done has waited for every launcher task, including cleanup."""
    skip_publish_dt_failure_unless_gate_open(context)
    ti = context['ti']
    task_ids = _direct_upstream_task_ids(context)
    states = _upstream_task_states(context, task_ids)
    if not any(
        _upstream_counts_as_failed(state, ti, task_id)
        for state, task_id in zip(states, task_ids)
    ):
        _skip_dt_failure_publication('No upstream DataTransformer task failed; not publishing dt_failed')


def get_result_code_from_xcom(ti, task_id):
    """Return the job result code the pod pushed via the KPO XCom sidecar, or None.

    Job pods write {"result_code": <int>} to /airflow/xcom/return.json (see
    datasurface.platforms.yellow.airflow_utils.write_result_code_to_xcom); with
    do_xcom_push=True the sidecar publishes it as the task's return_value XCom. Never raises:
    returns None when no usable value was pushed so callers can fall back to log parsing.
    """
    try:
        value = ti.xcom_pull(task_ids=task_id, key='return_value')
    except Exception:
        return None
    return get_result_code_from_payload(value)


def validate_committed_materializations(value):
    """Return only structurally valid committed-materialization records."""
    if not isinstance(value, dict):
        return []
    materializations = value.get('materializations')
    if not isinstance(materializations, list):
        return []
    valid = []
    for item in materializations:
        if not isinstance(item, dict) or item.get('event_type') != 'materialization_committed':
            continue
        if not isinstance(item.get('store_name'), str):
            continue
        if not isinstance(item.get('stream_key'), str):
            continue
        if isinstance(item.get('batch_id'), bool) or not isinstance(item.get('batch_id'), int):
            continue
        dataset_names = item.get('dataset_names')
        if not isinstance(dataset_names, list) or not dataset_names or not all(
            isinstance(name, str) and name for name in dataset_names
        ):
            continue
        valid.append(item)
    return valid


def get_committed_materializations_from_xcom(ti, task_id):
    """Return validated commit envelopes from a DataSurface job XCom.

    A successful process exit or DONE result is intentionally insufficient: only the
    runtime's materialization_committed envelope may produce Airflow Asset events.
    """
    try:
        value = ti.xcom_pull(task_ids=task_id, key='return_value')
    except Exception:
        return []
    return validate_committed_materializations(value)


def parse_job_result_from_log(content):
    """Extract the newest structured DataSurface job-result envelope from task logs.

    Supports both plain-text Airflow logs and JSON-formatted records whose ``message``
    contains the marker. The legacy result-code marker remains a final fallback.
    """
    if not content:
        return None
    marker = 'DATASURFACE_JOB_RESULT='
    decoder = json.JSONDecoder()
    for line in reversed(str(content).splitlines()):
        candidates = [line]
        try:
            outer = json.loads(line)
            if isinstance(outer, dict) and isinstance(outer.get('message'), str):
                candidates.insert(0, outer['message'])
        except (TypeError, ValueError):
            pass
        for candidate in candidates:
            if marker not in candidate:
                continue
            suffix = candidate.split(marker, 1)[1].lstrip()
            try:
                payload, _ = decoder.raw_decode(suffix)
            except (TypeError, ValueError):
                continue
            if isinstance(payload, dict):
                return payload
    return None


# Airflow task states that are terminal failures. A log marker must never outrank these:
# the scheduler's recorded state is authoritative about whether the pod succeeded, while log
# text is only evidence about what the pod managed to print (RT-111).
TERMINAL_FAILURE_TASK_STATES = ('failed', 'upstream_failed')


def get_job_outcome_from_log(content, strict: bool, task_state=None):
    """Return terminal decision, materializations, and structured fallback payload.

    RT-111: a task whose recorded state is a terminal failure cannot be talked back into
    success by its own log. A log can contain JOB_COMPLETED_SUCCESSFULLY from an earlier
    retry attempt, from a phase that completed before a later phase failed, or simply
    because the string was echoed; treating that as authoritative marks a failed batch
    successful, advances watermarks over missing data, and raises no alert.
    """
    if task_state in TERMINAL_FAILURE_TASK_STATES:
        raise Exception(
            f"task finished in state {task_state!r}; refusing to derive an outcome from log "
            + "markers because the recorded task state outranks anything printed in the log"
        )
    payload = parse_job_result_from_log(content)
    if payload is not None:
        code = get_result_code_from_payload(payload)
        if code is None:
            if strict:
                raise Exception("Structured job result did not contain a valid result_code")
            return 'wait_for_trigger', [], payload
        return (
            choose_next_action_from_result_code(code, strict),
            validate_committed_materializations(payload),
            payload,
        )
    return choose_next_action_from_log(content, strict), [], None


def get_committed_materializations(ti, result_task_id, fallback_task_id):
    """Read materializations from the pod XCom or the branch's parsed log fallback."""
    materializations = get_committed_materializations_from_xcom(ti, result_task_id)
    if materializations:
        return materializations
    try:
        fallback_payload = ti.xcom_pull(
            task_ids=fallback_task_id, key='fallback_job_result'
        )
    except Exception:
        return []
    return validate_committed_materializations(fallback_payload)


def publish_committed_asset_events(
    result_task_id,
    expected_asset_specs,
    fallback_task_id='check_result',
    **context,
):
    """Attach commit metadata to explicit Assets, tolerating model skew (0721-YCP-10).

    The task has static outlets so Airflow can render the DataSurface graph at parse time.
    It is branched around when no commit envelope exists. During a deploy overlap the
    runtime envelope and the statically rendered outlets can differ (the job ran against a
    newer/older model generation than the one that rendered this DAG). The old exact-set
    validation dropped EVERY event for an otherwise committed run, so Asset-driven
    downstream scheduling missed the whole run. Instead, publish the INTERSECTION of the
    committed envelope with the rendered outlets — a committed run always delivers the
    events the current DAG can carry — and log the skew difference loudly so the overlap
    is visible. An EMPTY intersection still fails closed: a malformed envelope that shares
    nothing with the declared outlets must not look like a quietly successful publish.
    """
    ti = context['ti']
    materializations = get_committed_materializations(
        ti, result_task_id, fallback_task_id
    )
    if not materializations:
        raise ValueError(
            f"Task '{result_task_id}' did not publish a committed materialization envelope"
        )

    expected_refs = {
        (spec['store_name'], spec['dataset_name']) for spec in expected_asset_specs
    }
    metadata_by_ref = {}
    for materialization in materializations:
        store_name = materialization['store_name']
        for dataset_name in materialization['dataset_names']:
            metadata_by_ref[(store_name, dataset_name)] = materialization
    observed_refs = set(metadata_by_ref)
    publishable_refs = observed_refs & expected_refs
    if observed_refs != expected_refs:
        if not publishable_refs:
            raise ValueError(
                "Committed materializations share no Asset with the DAG's declared outlets: "
                + f"expected={sorted(expected_refs)}, observed={sorted(observed_refs)}"
            )
        # Model skew: deliver what the current DAG can carry, and shout about the rest.
        # observed-only refs are committed data this DAG cannot emit events for (their
        # events arrive after the DAG re-renders and a later run succeeds); expected-only
        # refs are declared outlets the runtime did not commit this run.
        _logger.warning(
            "Model skew between runtime envelope and rendered Asset outlets; "
            "publishing intersection only: publishing=%s, "
            "committed_but_not_declared=%s, declared_but_not_committed=%s",
            sorted(publishable_refs),
            sorted(observed_refs - expected_refs),
            sorted(expected_refs - observed_refs),
        )

    outlet_events = context['outlet_events']
    for spec in expected_asset_specs:
        ref = (spec['store_name'], spec['dataset_name'])
        if ref not in publishable_refs:
            continue
        metadata = dict(metadata_by_ref[ref])
        metadata['dataset_name'] = spec['dataset_name']
        outlet_events[Asset(spec['uri'])].extra = metadata


def choose_next_action_after_asset_publish(branch_task_id, **context):
    """Route once to the terminal action, with or without Asset publication."""
    decision = context['ti'].xcom_pull(
        task_ids=branch_task_id, key='terminal_decision'
    )
    if decision not in ('reschedule_immediately', 'wait_for_trigger',
                        'wait_for_maintenance_end',
                        'record_ingestion_failure', 'record_datatransformer_failure'):
        raise ValueError(
            f"Task '{branch_task_id}' did not publish a valid terminal decision"
        )
    return decision


def _warn_xcom_result_missing(task_id):
    """Loud marker that DAG control flow is on the legacy log-scrape path for this task."""
    _logger.warning(
        f"No XCom result code from task '{task_id}' — FALLING BACK to parsing the executor-local "
        + "task log file. This fallback breaks under remote logging (S3/GCS/ES) or distributed "
        + "executors; the job pod should publish its result code via /airflow/xcom/return.json."
    )


def choose_next_action_from_log(content, strict: bool):
    """Decide next action from log content (FALLBACK path — prefer the XCom result code).
    - If DATASURFACE_RESULT_CODE is present: 1->reschedule, 0->wait, else error (strict) or wait.
    - Else, fall back to keywords used by DataTransformer jobs.
    - If nothing conclusive: error (strict) or wait.
    """
    import re
    if content:
        match = re.search(r'DATASURFACE_RESULT_CODE=(-?\d+)', content)
        if match:
            return choose_next_action_from_result_code(int(match.group(1)), strict)
        # Bare English keywords are a compatibility fallback only. Strict job
        # routing requires an explicit result marker so incidental application
        # log text cannot classify the run.
        if not strict:
            if "RESCHEDULE_IMMEDIATELY" in content:
                return 'reschedule_immediately'
            if "JOB_COMPLETED_SUCCESSFULLY" in content:
                return 'wait_for_trigger'
    # No content or no recognizable markers
    if strict:
        raise Exception("No result code found in logs")
    return 'wait_for_trigger'




# Merge env var helpers (for clearer messages and consistency)
def get_merge_env_names(config: PlatformConfig):
    """Return the expected env var names for merge DB credentials (config-driven)."""
    base = config['merge_db_credential_secret_name']
    return f"{base}_USER", f"{base}_PASSWORD"


def get_merge_env_names_template(credential_secret_name: str):
    """Return expected env var names for merge DB credentials (template-driven).
    
    The credential_secret_name is already K8s-normalized (lowercase, hyphens).
    Env vars use this name directly with _USER/_PASSWORD suffixes.
    """
    return f"{credential_secret_name}_USER", f"{credential_secret_name}_PASSWORD"


# Default args for dynamically created DAGs
INGESTION_DAG_DEFAULT_ARGS = {
    'owner': 'datasurface',
    'depends_on_past': False,
    'start_date': datetime(2025, 1, 1),
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 0,
    'retry_delay': timedelta(minutes=5),
}

# DAG type constants for parsing
# WARNING: These values MUST match the DAGIDSuffix enum in yellow_dp.py
# If you change these, you MUST also update the enum in:
#   src/datasurface/platforms/yellow/yellow_dp.py::DAGIDSuffix
DAG_TYPE_INFRASTRUCTURE = 'infrastructure'
DAG_TYPE_INGESTION = 'ingestion'
DAG_TYPE_DATATRANSFORMER = 'datatransformer'
DAG_TYPE_FACTORY = 'factory'
DAG_TYPE_DT_FACTORY = 'dt_factory'
DAG_TYPE_CQRS = 'cqrs'
DAG_TYPE_DC_RECONCILE = 'dc_reconcile'
DAG_TYPE_DT_INPUT_TRIGGER = 'dt_input_trigger'

# DAG ID suffixes - MUST match DAGIDSuffix enum in yellow_dp.py
DAG_SUFFIX_INFRASTRUCTURE = '_infrastructure'
DAG_SUFFIX_FACTORY = '_factory_dag'
DAG_SUFFIX_DT_FACTORY = '_datatransformer_factory'
DAG_SUFFIX_INGESTION = '_ingestion'
DAG_SUFFIX_DATATRANSFORMER = '_datatransformer'
DAG_SUFFIX_CQRS = '_cqrs'
DAG_SUFFIX_DC_RECONCILE = '_reconcile'
# The per-platform DataTransformer input-trigger evaluator: {platform}_dt_input_trigger
# (yellow_dp.py buildDTInputTriggerDagId).
DAG_SUFFIX_DT_INPUT_TRIGGER = '_dt_input_trigger'
DAG_PLATFORM_SEPARATOR = '__'


def datatransformer_dag_id(platform_name: str, workspace_name: str) -> str:
    """The DAG id of a workspace's DataTransformer execution DAG. The DT DAG names itself with it, its own
    reschedule targets it, and the input-trigger evaluator DAG maps due workspaces to DAGs with it."""
    return f'{platform_name}{DAG_PLATFORM_SEPARATOR}{workspace_name}{DAG_SUFFIX_DATATRANSFORMER}'


def _parse_dag_id(dag_id: str) -> dict:
    """Parse a dag_id to determine its type and extract components.
    
    Returns a dict with:
        - 'type': One of DAG_TYPE_* constants
        - 'platform': Platform name (if applicable)
        - 'stream_key': Stream key (for ingestion DAGs)
        - 'workspace': Workspace name (for datatransformer DAGs)
        - 'psp': PSP name (for CQRS DAGs)
        - 'crg': CRG name (for CQRS DAGs)
        - 'dc': Data container name (for CQRS DAGs)
    """
    result = {'type': None, 'dag_id': dag_id}
    
    # Infrastructure DAG: {psp_k8s_name}_infrastructure
    # or multi-shard: {psp_k8s_name}_infrastructure_shard_{N} (0721-YCP-1)
    _infra_shard_marker = '_infrastructure_shard_'
    if _infra_shard_marker in dag_id:
        _idx = dag_id.rfind(_infra_shard_marker)
        _suffix = dag_id[_idx + len(_infra_shard_marker):]
        if _idx != -1 and _suffix.isdigit():
            result['type'] = DAG_TYPE_INFRASTRUCTURE
            result['psp_k8s_name'] = dag_id[:_idx]
            result['shard_number'] = int(_suffix)
            return result
    if dag_id.endswith('_infrastructure'):
        result['type'] = DAG_TYPE_INFRASTRUCTURE
        result['psp_k8s_name'] = dag_id[:-15]  # Remove '_infrastructure'
        return result
    
    # Factory DAG: {platform}_factory_dag
    if dag_id.endswith('_factory_dag'):
        result['type'] = DAG_TYPE_FACTORY
        result['platform'] = dag_id[:-12]  # Remove '_factory_dag'
        return result
    
    # DataTransformer Factory DAG: {platform}_datatransformer_factory
    if dag_id.endswith('_datatransformer_factory'):
        result['type'] = DAG_TYPE_DT_FACTORY
        result['platform'] = dag_id[:-24]  # Remove '_datatransformer_factory'
        return result

    # DataTransformer input-trigger evaluator DAG: {platform}_dt_input_trigger
    if dag_id.endswith(DAG_SUFFIX_DT_INPUT_TRIGGER):
        result['type'] = DAG_TYPE_DT_INPUT_TRIGGER
        result['platform'] = dag_id[:-len(DAG_SUFFIX_DT_INPUT_TRIGGER)]
        return result

    # CQRS DAG: {psp}_{crg}_{dc}_cqrs
    if dag_id.endswith('_cqrs'):
        result['type'] = DAG_TYPE_CQRS
        # CQRS format: psp_crg_dc_cqrs - need to parse carefully
        # The PSP, CRG, and DC names can contain underscores, so we need DB lookup
        result['cqrs_prefix'] = dag_id[:-5]  # Remove '_cqrs'
        return result

    # Data-container reconcile DAG: {psp}_{dc}_reconcile. PSP and data
    # container names can both contain underscores, so the configuration row
    # is looked up by the complete DAG ID rather than parsing the prefix.
    if dag_id.endswith(DAG_SUFFIX_DC_RECONCILE):
        result['type'] = DAG_TYPE_DC_RECONCILE
        return result
    
    # Ingestion DAG: {platform}__{stream_key}_ingestion
    if dag_id.endswith('_ingestion') and '__' in dag_id:
        result['type'] = DAG_TYPE_INGESTION
        # Split on double underscore to separate platform from stream_key
        prefix = dag_id[:-10]  # Remove '_ingestion'
        parts = prefix.split('__', 1)
        if len(parts) == 2:
            result['platform'] = parts[0]
            result['stream_key'] = parts[1]
        return result
    
    # DataTransformer DAG: {platform}__{workspace}_datatransformer
    if dag_id.endswith('_datatransformer') and '__' in dag_id:
        result['type'] = DAG_TYPE_DATATRANSFORMER
        # Split on double underscore to separate platform from workspace
        prefix = dag_id[:-16]  # Remove '_datatransformer'
        parts = prefix.split('__', 1)
        if len(parts) == 2:
            result['platform'] = parts[0]
            result['workspace'] = parts[1]
        return result
    
    return result  # Unknown type


@_with_dag_publication
def _create_single_ingestion_dag(dag_id: str, platform: str) -> Optional[DAG]:
    """Create a single ingestion DAG by querying just that record from the database using dag_id as PK."""
    try:
        engine = build_merge_engine_from_env_template(
            credential_secret_name='postgres-demo-merge',
            credential_secret_type='USER_PASSWORD',
            driver='postgresql+psycopg',
            host='ds-aws-pilot-test-postgres.ceziu2wcs0eo.us-east-1.rds.amazonaws.com',
            port=5432,
            database='merge_db',
            query_driver=''
        )
        if engine is None:
            return None
        
        try:
            # Query for the platform's factory config to get the ingestion table name
            factory_table_name = 'ds_ctl_demo_psp.factory_dags'
            factory_dag_id = f"{platform}_factory_dag"
            factory_row = _publication_one(engine, factory_table_name, factory_dag_id)
                
            if not factory_row:
                return None
            
            platform_config = json.loads(factory_row[0])
            
            # Query for the specific ingestion stream by dag_id (direct lookup)
            dag_table = platform_config['phys_dag_table_name']
            stream_row = _publication_one(engine, dag_table, dag_id)
                
            if not stream_row:
                return None
            
            stream_config = json.loads(stream_row[0])
            return create_ingestion_stream_dag(platform_config, stream_config)
        finally:
            engine.dispose()
    except Exception as e:
        # Fail closed into Airflow's import-error channel: a silent
        # return None removes the DAG from the schedule (data silence).
        # Intentional missing-row returns above still return None.
        _logger.exception(f"Failed to create single ingestion DAG {dag_id}: {e}")
        raise


@_with_dag_publication
def _create_single_datatransformer_dag(dag_id: str, platform: str) -> Optional[DAG]:
    """Create a single datatransformer DAG by querying just that record from the database using dag_id as PK."""
    try:
        engine = build_merge_engine_from_env_template(
            credential_secret_name='postgres-demo-merge',
            credential_secret_type='USER_PASSWORD',
            driver='postgresql+psycopg',
            host='ds-aws-pilot-test-postgres.ceziu2wcs0eo.us-east-1.rds.amazonaws.com',
            port=5432,
            database='merge_db',
            query_driver=''
        )
        if engine is None:
            return None
        
        try:
            # Query for the platform's factory config to get the datatransformer table name
            factory_table_name = 'ds_ctl_demo_psp.factory_dags'
            factory_dag_id = f"{platform}_datatransformer_factory"
            factory_row = _publication_one(engine, factory_table_name, factory_dag_id)
                
            if not factory_row:
                return None
            
            platform_config = json.loads(factory_row[0])
            
            # Query for the specific datatransformer by dag_id (direct lookup)
            dt_table = platform_config['phys_datatransformer_table_name']
            dt_row = _publication_one(engine, dt_table, dag_id)
                
            if not dt_row:
                return None
            
            dt_config = json.loads(dt_row[0])
            return create_datatransformer_execution_dag(platform_config, dt_config)
        finally:
            engine.dispose()
    except Exception as e:
        # Fail closed into Airflow's import-error channel: a silent
        # return None removes the DAG from the schedule (data silence).
        # Intentional missing-row returns above still return None.
        _logger.exception(f"Failed to create single datatransformer DAG {dag_id}: {e}")
        raise


@_with_dag_publication
def _create_single_cqrs_dag(dag_id: str) -> Optional[DAG]:
    """Create a single CQRS DAG by direct lookup using dag_id as primary key."""
    try:
        engine = build_merge_engine_from_env_template(
            credential_secret_name='postgres-demo-merge',
            credential_secret_type='USER_PASSWORD',
            driver='postgresql+psycopg',
            host='ds-aws-pilot-test-postgres.ceziu2wcs0eo.us-east-1.rds.amazonaws.com',
            port=5432,
            database='merge_db',
            query_driver=''
        )
        if engine is None:
            return None

        try:
            # Direct lookup by dag_id (O(1) indexed lookup)
            cqrs_table_name = 'ds_ctl_demo_psp.cqrs_dags'
            row = _publication_one(engine, cqrs_table_name, dag_id)

            if row:
                config = json.loads(row[0])
                return create_cqrs_execution_dag(config)

            return None
        finally:
            engine.dispose()
    except Exception as e:
        # Fail closed into Airflow's import-error channel: a silent
        # return None removes the DAG from the schedule (data silence).
        # Intentional missing-row returns above still return None.
        _logger.exception(f"Failed to create single CQRS DAG {dag_id}: {e}")
        raise


@_with_dag_publication
def _create_single_dc_reconcile_dag(dag_id: str) -> Optional[DAG]:
    """Create one DC reconcile DAG with an indexed lookup by complete DAG ID."""
    try:
        engine = build_merge_engine_from_env_template(
            credential_secret_name='postgres-demo-merge',
            credential_secret_type='USER_PASSWORD',
            driver='postgresql+psycopg',
            host='ds-aws-pilot-test-postgres.ceziu2wcs0eo.us-east-1.rds.amazonaws.com',
            port=5432,
            database='merge_db',
            query_driver=''
        )
        if engine is None:
            return None

        try:
            reconcile_table_name = 'ds_ctl_demo_psp.dc_reconcile_dags'
            row = _publication_one(engine, reconcile_table_name, dag_id)

            if row:
                return create_dc_reconcile_dag(json.loads(row[0]))

            return None
        finally:
            engine.dispose()
    except Exception as e:
        # Fail closed into Airflow's import-error channel: a silent
        # return None removes the DAG from the schedule (data silence).
        # Intentional missing-row returns above still return None.
        _logger.exception(f"Failed to create single DC reconcile DAG {dag_id}: {e}")
        raise


@_with_dag_publication
def _create_single_factory_dag(dag_id: str) -> Optional[DAG]:
    """Create a single platform factory DAG by querying just that record from the database using dag_id as PK."""
    try:
        engine = build_merge_engine_from_env_template(
            credential_secret_name='postgres-demo-merge',
            credential_secret_type='USER_PASSWORD',
            driver='postgresql+psycopg',
            host='ds-aws-pilot-test-postgres.ceziu2wcs0eo.us-east-1.rds.amazonaws.com',
            port=5432,
            database='merge_db',
            query_driver=''
        )
        if engine is None:
            return None
        
        try:
            factory_table_name = 'ds_ctl_demo_psp.factory_dags'
            row = _publication_one(engine, factory_table_name, dag_id)
                
            if not row:
                return None
            
            config = json.loads(row[0])
            return create_platform_factory_dag(config)
        finally:
            engine.dispose()
    except Exception as e:
        # Fail closed into Airflow's import-error channel: a silent
        # return None removes the DAG from the schedule (data silence).
        # Intentional missing-row returns above still return None.
        _logger.exception(f"Failed to create single factory DAG {dag_id}: {e}")
        raise


@_with_dag_publication
def _create_single_dt_factory_dag(dag_id: str) -> Optional[DAG]:
    """Create a single datatransformer factory DAG by querying just that record from the database using dag_id as PK."""
    try:
        engine = build_merge_engine_from_env_template(
            credential_secret_name='postgres-demo-merge',
            credential_secret_type='USER_PASSWORD',
            driver='postgresql+psycopg',
            host='ds-aws-pilot-test-postgres.ceziu2wcs0eo.us-east-1.rds.amazonaws.com',
            port=5432,
            database='merge_db',
            query_driver=''
        )
        if engine is None:
            return None
        
        try:
            factory_table_name = 'ds_ctl_demo_psp.factory_dags'
            row = _publication_one(engine, factory_table_name, dag_id)
                
            if not row:
                return None
            
            config = json.loads(row[0])
            return create_datatransformer_factory_dag(config)
        finally:
            engine.dispose()
    except Exception as e:
        # Fail closed into Airflow's import-error channel: a silent
        # return None removes the DAG from the schedule (data silence).
        # Intentional missing-row returns above still return None.
        _logger.exception(f"Failed to create single DT factory DAG {dag_id}: {e}")
        raise


@_with_dag_publication
def _create_single_dt_input_trigger_dag(dag_id: str) -> Optional[DAG]:
    """Create a platform's input-trigger evaluator DAG from its factory-table row, looked up by dag_id."""
    try:
        engine = build_merge_engine_from_env_template(
            credential_secret_name='postgres-demo-merge',
            credential_secret_type='USER_PASSWORD',
            driver='postgresql+psycopg',
            host='ds-aws-pilot-test-postgres.ceziu2wcs0eo.us-east-1.rds.amazonaws.com',
            port=5432,
            database='merge_db',
            query_driver=''
        )
        if engine is None:
            return None

        try:
            factory_table_name = 'ds_ctl_demo_psp.factory_dags'
            row = _publication_one(engine, factory_table_name, dag_id)

            if not row:
                return None

            config = json.loads(row[0])
            evaluator_dag = create_dt_input_trigger_dag(config, config['dt_input_trigger'])
            if evaluator_dag.dag_id != dag_id:
                raise ValueError(f"evaluator row {dag_id} builds DAG {evaluator_dag.dag_id}")
            return evaluator_dag
        finally:
            engine.dispose()
    except Exception as e:
        # Fail closed into Airflow's import-error channel, like the other single-DAG builders: a silent
        # return None removes the DAG from the schedule. Intentional missing-row returns above still return None.
        _logger.exception(f"Failed to create single DT input-trigger DAG {dag_id}: {e}")
        raise


def _create_only_target_dag(target_dag_id: str) -> Optional[str]:
    """Create only the specific DAG needed for task execution.
    
    This is an optimization for Airflow 3.x where the SDK task runner re-imports
    the Python file for every task. Instead of recreating ALL dynamic DAGs
    (which could be 1000+), we parse the dag_id to determine its type and
    query the database directly by dag_id (which is now the primary key).
    
    Returns a status message or None if the DAG couldn't be created.
    """
    parsed = _parse_dag_id(target_dag_id)
    dag_type = parsed.get('type')
    
    if dag_type is None:
        # boundAirflowDagId() preserves short IDs but replaces the tail of IDs
        # over Airflow's 250-character limit with a digest. A bounded reconcile
        # ID therefore no longer ends in ``_reconcile`` and cannot be typed from
        # its suffix. Probe the reconcile table by its complete primary key
        # before considering the legacy full-load fallback.
        dag_obj = _create_single_dc_reconcile_dag(target_dag_id)
        if dag_obj:
            globals()[target_dag_id] = dag_obj
            return f"Created single DC reconcile DAG: {target_dag_id}"
        _logger.debug(f"Unknown DAG type for {target_dag_id}, skipping optimization")
        return None
    
    dag_obj = None
    
    if dag_type == DAG_TYPE_INFRASTRUCTURE:
        # Infrastructure DAG is statically defined, no dynamic creation needed
        return f"Infrastructure DAG {target_dag_id} is static"
    
    elif dag_type == DAG_TYPE_INGESTION:
        # Parse platform to find the per-platform table, then lookup by dag_id
        platform = parsed.get('platform')
        if platform:
            dag_obj = _create_single_ingestion_dag(target_dag_id, platform)
            if dag_obj:
                globals()[target_dag_id] = dag_obj
                return f"Created single ingestion DAG: {target_dag_id}"
    
    elif dag_type == DAG_TYPE_DATATRANSFORMER:
        # Parse platform to find the per-platform table, then lookup by dag_id
        platform = parsed.get('platform')
        if platform:
            dag_obj = _create_single_datatransformer_dag(target_dag_id, platform)
            if dag_obj:
                globals()[target_dag_id] = dag_obj
                return f"Created single datatransformer DAG: {target_dag_id}"
    
    elif dag_type == DAG_TYPE_FACTORY:
        # Factory DAGs: lookup directly by dag_id
        dag_obj = _create_single_factory_dag(target_dag_id)
        if dag_obj:
            globals()[target_dag_id] = dag_obj
            return f"Created single factory DAG: {target_dag_id}"
    
    elif dag_type == DAG_TYPE_DT_FACTORY:
        # DT Factory DAGs: lookup directly by dag_id
        dag_obj = _create_single_dt_factory_dag(target_dag_id)
        if dag_obj:
            globals()[target_dag_id] = dag_obj
            return f"Created single DT factory DAG: {target_dag_id}"

    elif dag_type == DAG_TYPE_DT_INPUT_TRIGGER:
        # The evaluator DAG's row is in the factory table, keyed by its dag_id
        dag_obj = _create_single_dt_input_trigger_dag(target_dag_id)
        if dag_obj:
            globals()[target_dag_id] = dag_obj
            return f"Created single DT input-trigger DAG: {target_dag_id}"

    elif dag_type == DAG_TYPE_CQRS:
        # Direct lookup by dag_id - no need to parse prefix
        dag_obj = _create_single_cqrs_dag(target_dag_id)
        if dag_obj:
            globals()[target_dag_id] = dag_obj
            return f"Created single CQRS DAG: {target_dag_id}"

    elif dag_type == DAG_TYPE_DC_RECONCILE:
        # Direct lookup by complete DAG ID keeps task startup O(1) even when
        # the Airflow file contains thousands of dynamic DAGs.
        dag_obj = _create_single_dc_reconcile_dag(target_dag_id)
        if dag_obj:
            globals()[target_dag_id] = dag_obj
            return f"Created single DC reconcile DAG: {target_dag_id}"
    
    # If we couldn't create the specific DAG, return None to fall back to full creation
    _logger.debug(f"Could not create single DAG for {target_dag_id}, type={dag_type}")
    return None

DATATRANSFORMER_DAG_DEFAULT_ARGS = {
    'owner': 'datasurface',
    'depends_on_past': False,
    'start_date': datetime(2025, 1, 1),
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 0,
    'retry_delay': timedelta(minutes=5),
}


@_with_dag_publication
def load_platform_configurations(config: PlatformConfig):
    """Load configurations from database and create DAG objects - identical to original template"""
    generated_dags = {}

    try:
        import sqlalchemy
        from sqlalchemy import create_engine, text
        from sqlalchemy.engine import URL

        # Create database connection using helper
        engine = build_merge_engine_from_env(config)
        if engine is None:
            expected_user, expected_pwd = get_merge_env_names(config)
            # Do NOT return {} here: an empty desired set makes sync_dag_lifecycle remove every
            # dynamic DAG (drop to 1). Raise instead so the enclosing handler re-raises and the
            # sync is skipped, preserving existing DAGs until creds reappear — same contract as a
            # transient read failure. Only a successful read of 0 active rows legitimately yields {}.
            raise RuntimeError(f"Missing Merge SQL credentials in environment variables: {expected_user}, {expected_pwd}")

        try:
            # Read from the platform-specific airflow_dsg table
            # dag_id is now the primary key for direct lookup
            # Shard filter ensures each DAG file only loads its assigned DAGs
            config = _publication_platform_config(engine, config)
            table_name = config['phys_dag_table_name']
            rows = _publication_rows(engine, table_name)
        finally:
            # Always dispose the engine to prevent connection pool leaks
            engine.dispose()

        # Map rows to DAGs using shared helper
        # dag_id is stored directly in the table, no need to reconstruct
        desired = map_rows_to_dags(
            rows,
            lambda r: (
                r[0],  # dag_id is the first column
                create_ingestion_stream_dag(config, json.loads(r[1]))
            )
        )
        generated_dags.update(desired)

    except Exception as e:
        # Do NOT collapse to an empty config on failure: an empty result makes the factory remove
        # every dynamic DAG (drop to 1). Re-raise so the sync is skipped and existing DAGs are
        # preserved until the next run reconnects. A genuine empty config (read OK, 0 active rows)
        # returns {} via the normal path below and is intentional.
        print(f"Error loading platform configurations: {e}")
        _logger.error(f"Error loading platform configurations: {e}")
        raise

    return generated_dags

def find_existing_factory_dags(platform_name: str):
    """Find all DAGs in globals() that were previously created by this ingestion factory"""
    factory_dags = {}
    platform_prefix = f"{platform_name}__"

    for name, obj in globals().items():
        if (name.startswith(platform_prefix) and
            name.endswith("_ingestion") and
            not name.endswith("_datatransformer") and  # Exclude DataTransformer execution DAGs
            hasattr(obj, 'dag_id')):
            factory_dags[name] = obj

    return factory_dags

@_with_dag_publication
def sync_dynamic_dags(config: PlatformConfig, **context):
    """Task that synchronizes dynamic DAGs with database configuration - identical to original template"""
    platform_name = config['platform_name']
    
    def log_info(msg):
        _logger.info(msg)
        print(msg)

    try:
        log_info("=" * 80)
        log_info("🏭 FACTORY DAG EXECUTION - Dynamic DAG Lifecycle Management")
        log_info(f"📍 Platform: {platform_name}")
        log_info("=" * 80)

        # Step 1: Find existing factory DAGs
        log_info("🔍 Scanning for existing factory-managed DAGs...")
        existing_dags = find_existing_factory_dags(platform_name)
        log_info(f"   Found {len(existing_dags)} existing DAGs from previous factory runs")

        # Step 2: Load current configurations from database
        log_info("📊 Loading current configurations from database...")
        current_dags = load_platform_configurations(config)
        log_info(f"   Found {len(current_dags)} active configurations in database")

        # Step 3: Calculate lifecycle changes (for summary) and apply
        existing_dag_ids = set(existing_dags.keys())
        current_dag_ids = set(current_dags.keys())
        to_create = current_dag_ids - existing_dag_ids
        to_remove = existing_dag_ids - current_dag_ids
        to_update = current_dag_ids & existing_dag_ids

        log_info("")
        log_info("📋 LIFECYCLE ANALYSIS:")
        log_info(f"   🆕 To Create: {len(to_create)} DAGs")
        log_info(f"   🗑️  To Remove: {len(to_remove)} DAGs")
        log_info(f"   🔄 To Update: {len(to_update)} DAGs")

        sync_dag_lifecycle(existing_dags, current_dags, log_info)

        total_changes = len(to_remove) + len(to_create) + len(to_update)
        log_info(f"📊 TOTAL CHANGES: {total_changes}")
        log_info(f"📊 ACTIVE DAGS: {len(current_dags)} (after lifecycle management)")

        summary = f"✅ Lifecycle complete: -{len(to_remove)} +{len(to_create)} ~{len(to_update)} = {len(current_dags)} active DAGs"
        return summary

    except Exception as e:
        _logger.error(f"❌ Factory DAG failed: {str(e)}")
        raise Exception(f"❌ Factory DAG failed: {str(e)}")

def create_platform_factory_dag(config: PlatformConfig) -> DAG:
    """Create a platform factory DAG from configuration - identical to yellow_platform_factory_dag.py.j2"""
    platform_name = config['platform_name']
    factory_default_args = {
        'priority_weight': SYSTEM_DAG_PRIORITY_WEIGHT,
        'weight_rule': SYSTEM_DAG_WEIGHT_RULE,
    }

    # Create the visible Factory DAG that appears in Airflow UI
    factory_dag = DAG(
        f'{platform_name}_factory_dag',
        default_args=factory_default_args,
        description=f'Factory DAG for {platform_name} - Creates and manages dynamic ingestion stream DAGs',
        schedule='*/5 * * * *',  # Check for configuration changes every 5 minutes
        start_date=datetime(2025, 1, 1),
        max_active_runs=1,
        catchup=False,
        is_paused_upon_creation=False,
        tags=['datasurface', 'ingestion_factory', 'factory', platform_name, 'dynamic-dag-manager']
    )

    # Create the factory task
    # Airflow 3.x: provide_context removed - context always provided
    sync_task = PythonOperator(
        task_id='sync_dynamic_dags',
        python_callable=lambda **context: sync_dynamic_dags(config, **context),
        priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
        weight_rule=SYSTEM_DAG_WEIGHT_RULE,
        dag=factory_dag
    )

    # Also execute once during DAG discovery for immediate availability
    # This provides backward compatibility with the current behavior
    try:
        initial_dags = load_platform_configurations(config)
        for dag_id, dag_object in initial_dags.items():
            globals()[dag_id] = dag_object
    except Exception as e:
        # Re-raise so the DAG-file parse FAILS on a transient read error. Airflow then retains the
        # previously-parsed DAGs (full set) rather than registering a successful-but-empty parse
        # that drops everything to just the factory DAG. load_* only raises on real read failures.
        print(f"Warning: Failed to load initial dynamic DAGs during discovery: {e}")
        _logger.error(f"Failed to load initial dynamic DAGs during discovery: {e}")
        raise

    return factory_dag

# Copy the exact DataTransformer factory DAG creation logic from the original template
# This is identical to datatransformer_factory_dag.py.j2 functionality

def determine_next_action(**context):
    """Determine whether to reschedule or wait from the jobs' XCom-pushed result codes
    (strict mode for DataTransformer). Parsing executor-local log files remains only as a
    fallback for tasks that pushed no XCom result."""
    dag_id = context['dag'].dag_id
    run_id = context['dag_run'].run_id
    task_id_suffix = context.get('task_id_suffix', 'job')
    result_task_id = context.get('result_task_id')
    if not result_task_id:
        result_task_id = f'datatransformer_{task_id_suffix}' if 'datatransformer' in dag_id else f'output_ingestion_{task_id_suffix}'
    critical_task_ids = context.get('critical_task_ids') or [result_task_id]
    failure_task_id = context.get('failure_task_id', 'record_datatransformer_failure')
    ti = context['ti']

    # NOT_DUE: the preload of a run the input evaluator started found the DataTransformer no longer due. It allocated
    # nothing, and the input_trigger_gate skipped the DT pod and output ingestion. The run ends green through the
    # no-publication route to wait_for_trigger: no Asset event, no reschedule, no failure. This must be decided
    # before the critical-task checks, which would read the skipped tasks as failed. Only a branch configured for it
    # (not_due_task_id) honours the code; elsewhere code 2 is an unknown result code and fails the run.
    # Code 2 only ever comes from a preload that succeeded: transformerjob.run() publishes main()'s code on its exit-0
    # path, and a preload that raised publishes -1 and exits 1. So the task-instance state check below adds nothing.
    # On Airflow 3 it is inert anyway: a task cannot query the metadata database, so _get_task_instance_state
    # returns None.
    not_due_task_id = context.get('not_due_task_id')
    if (
        not_due_task_id
        and get_result_code_from_xcom(ti, not_due_task_id) == DT_PRELOAD_NOT_DUE_RESULT_CODE
        and _get_task_instance_state(dag_id, run_id, not_due_task_id) in ('success', None)
    ):
        ti.xcom_push(key='branch_success', value=True)
        ti.xcom_push(key='terminal_decision', value='wait_for_trigger')
        ti.xcom_push(key='branch_decision', value='route_without_asset_publish')
        return 'route_without_asset_publish'

    for critical_task_id in critical_task_ids:
        task_state = _get_task_instance_state(dag_id, run_id, critical_task_id)
        if task_state != 'success':
            # A failed output-ingestion pod may have committed one or more
            # batches before the later batch failed. Keep that envelope alive
            # for the result-task branch so Asset events are still published.
            critical_code = get_result_code_from_xcom(ti, critical_task_id)
            critical_materializations = get_committed_materializations_from_xcom(
                ti, critical_task_id
            )
            if (
                critical_task_id == result_task_id
                and critical_materializations
                and critical_code is not None
                and critical_code < 0
            ):
                continue
            if task_state is None:
                try:
                    # Airflow 3 can expose a transient None state inside this branch task even
                    # after the worker task has emitted its authoritative result. Prefer the
                    # XCom-pushed result code; only parse the log file when no XCom is present.
                    if critical_code is not None:
                        try:
                            choose_next_action_from_result_code(critical_code, strict=True)
                        except Exception:
                            # Let the result-task handling below publish a
                            # durable commit envelope even when the pod failed
                            # after an earlier commit.
                            if critical_task_id == result_task_id and critical_materializations:
                                continue
                            raise
                        continue
                    _warn_xcom_result_missing(critical_task_id)
                    critical_log = read_latest_task_log(dag_id, run_id, critical_task_id)
                    # task_state is None in this branch by construction; passed explicitly so the
                    # precedence rule is visible at both fallback sites rather than implied here.
                    get_job_outcome_from_log(critical_log, strict=True, task_state=task_state)
                    continue
                except Exception:
                    pass
            if task_state:
                reason = f"{critical_task_id} finished in state {task_state}"
            else:
                reason = f"{critical_task_id} did not succeed (task state unavailable)"
            ti.xcom_push(key='branch_success', value=True)
            ti.xcom_push(key='failure_reason', value=reason)
            ti.xcom_push(key='terminal_decision', value=failure_task_id)
            return 'route_without_asset_publish'

    try:
        code = get_result_code_from_xcom(ti, result_task_id)
        if code is not None:
            materializations = get_committed_materializations_from_xcom(ti, result_task_id)
            try:
                terminal_decision = choose_next_action_from_result_code(code, strict=True)
            except Exception as error:
                if not materializations:
                    raise
                terminal_decision = failure_task_id
                ti.xcom_push(key='failure_reason', value=str(error))
        else:
            _warn_xcom_result_missing(result_task_id)
            content = read_latest_task_log(dag_id, run_id, result_task_id)
            # RT-111: pass the recorded task state so a stale success marker in the log cannot
            # override it. The critical-task loop above only reaches its log fallback when the
            # state is a transient None, but this second fallback is reached whenever the result
            # task pushed no XCom -- including when result_task_id is absent from
            # critical_task_ids and its state was therefore never examined.
            result_task_state = _get_task_instance_state(dag_id, run_id, result_task_id)
            terminal_decision, materializations, fallback_payload = get_job_outcome_from_log(
                content, strict=True, task_state=result_task_state
            )
            if fallback_payload is not None:
                ti.xcom_push(key='fallback_job_result', value=fallback_payload)
    except Exception as e:
        ti.xcom_push(key='branch_success', value=True)
        ti.xcom_push(
            key='failure_reason',
            value=f"{result_task_id} result handling failed: {e}",
        )
        ti.xcom_push(key='terminal_decision', value=failure_task_id)
        return 'route_without_asset_publish'

    # Airflow 3.x: Explicitly push XCom to ensure downstream tasks can detect success
    # BranchPythonOperator auto-push may not work reliably in Airflow 3.x SDK
    publish_assets_enabled = context.get('publish_assets_enabled', True)
    if materializations and not publish_assets_enabled:
        # Config rows written by a pre-asset image carry no output_dataset_list, so this
        # DAG declares no Asset outlets. Publishing would fail the exact-set outlet check
        # and fail a successful run; skip publication until model merge rewrites the row.
        _logger.warning(
            "Job reported committed materializations but the DT config row carries no "
            "output dataset list (pre-asset config row); skipping Asset event publication "
            "until the infrastructure DAG regenerates the row."
        )
    # Do not self-retrigger a KEEP_WORKING loop across a planned maintenance window.
    if (
        terminal_decision == 'reschedule_immediately'
        and is_in_maintenance_window(
            datetime.now(timezone.utc),
            context.get('maintenance_windows'),
        )
    ):
        _logger.info(
            f"DAG {dag_id} is inside a planned maintenance window; "
            "suppressing reschedule_immediately and waiting for the next scheduled trigger."
        )
        terminal_decision = 'wait_for_trigger'

    branch_decision = (
        'publish_asset_events'
        if materializations and publish_assets_enabled
        else terminal_decision
        if terminal_decision == failure_task_id
        else 'route_without_asset_publish'
    )
    ti.xcom_push(key='branch_success', value=True)
    ti.xcom_push(key='terminal_decision', value=terminal_decision)
    ti.xcom_push(key='branch_decision', value=branch_decision)
    return branch_decision


def preload_was_due(preload_task_id: str = 'preload_dt_batch_job', **context) -> bool:
    """The input_trigger_gate ShortCircuit between the preload and the DataTransformer pod.

    False (skip the DataTransformer pod, and output ingestion with it) iff the preload ended the run as NOT_DUE.
    A run the input evaluator started was gated by its preload, so if that preload pushed no result the gate cannot
    know whether a batch was allocated: it fails closed rather than run user code. Every other start was never
    gated, and runs as it always has.
    """
    code = get_result_code_from_xcom(context['ti'], preload_task_id)
    if code == DT_PRELOAD_NOT_DUE_RESULT_CODE:
        return False
    if code is None and dag_run_conf(context.get('dag_run')).get('triggered_by') == DT_INPUT_EVALUATOR_TRIGGERED_BY:
        raise Exception(
            f"{preload_task_id} of an input-evaluator run pushed no result code, so whether it allocated a batch is "
            + "unknown; refusing to run the DataTransformer. The next evaluator cycle re-evaluates it.")
    return True

"""Authoritative runtime rules included verbatim in standalone generated DAGs.

Keep this module source-only in compiled wheels. It may depend only on the
standard library: generated Airflow processes do not install DataSurface.
"""

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime as _dt_datetime, time as _dt_time, timezone as _dt_timezone
import hashlib
import logging
import os
import re
import shutil
import tempfile
from zoneinfo import ZoneInfo as _ZoneInfo

_maintenance_window_logger = logging.getLogger(__name__)

__all__ = [
    "build_postgres_keypair_connect_args",
    "build_mysql_keypair_connect_args",
    "_expected_dt_cache_key",
    "is_in_maintenance_window",
    "build_airflow_schedule",
]


def build_postgres_keypair_connect_args(
        private_key_content: str, *, environ: Mapping[str, str],
        client_cert_content: str | None = None,
        ca_cert_content: str | None = None,
        tls_material_loader: Callable[[], tuple[str | None, str | None]] | None = None,
        passphrase: str | None = None) -> tuple[dict[str, str], str | None]:
    """Resolve TLS precedence and materialize private files; caller owns cleanup.

    A non-empty *passphrase* decrypts an encrypted client key: libpq receives it as
    ``sslpassword`` (1008-PG-ENCRYPTED-PRIVATE-KEY). Without one the arguments are unchanged."""
    ssl_ca = environ.get("TEST_PG_SSL_CA")
    ssl_cert = environ.get("TEST_PG_SSL_CERT")
    ssl_key = environ.get("TEST_PG_SSL_KEY")
    if ssl_ca and ssl_cert and ssl_key:
        file_paths = {
            "sslmode": "verify-full", "sslrootcert": ssl_ca,
            "sslcert": ssl_cert, "sslkey": ssl_key,
        }
        if passphrase:
            file_paths["sslpassword"] = passphrase
        return file_paths, None
    if tls_material_loader is not None and (not client_cert_content or not ca_cert_content):
        loaded_client_cert, loaded_ca_cert = tls_material_loader()
        client_cert_content = client_cert_content or loaded_client_cert
        ca_cert_content = ca_cert_content or loaded_ca_cert
    ssl_ca_content = ca_cert_content or environ.get("PG_SSL_CA_CONTENT")
    ssl_cert_content = client_cert_content or environ.get("PG_SSL_CERT_CONTENT")
    if not ssl_ca_content or not ssl_cert_content or not private_key_content:
        raise ValueError(
            "PostgreSQL SSL client cert auth requires either file paths "
            "(TEST_PG_SSL_CA, TEST_PG_SSL_CERT, TEST_PG_SSL_KEY) or content "
            "(PG_SSL_CA_CONTENT, PG_SSL_CERT_CONTENT, and private_key_content); "
            "store CLIENT_CERT and CA_CERT in the PRIVATE_KEY_AUTH credential secret")
    directory = tempfile.mkdtemp(prefix="pg_ssl_")
    try:
        paths = {"sslmode": "verify-full"}
        for field, file_name, content in (
                ("sslrootcert", "root.crt", ssl_ca_content),
                ("sslcert", "client.crt", ssl_cert_content),
                ("sslkey", "client.key", private_key_content)):
            path = os.path.join(directory, file_name)
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w") as handle:
                handle.write(content)
            paths[field] = path
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    if passphrase:
        paths["sslpassword"] = passphrase
    return paths, directory


def _require_client_certificate_material(
        dialect: str, private_key_content: str, client_cert_content: str | None,
        ca_cert_content: str | None) -> None:
    """Refuse a certificate login that lacks any of its three PEM parts, naming only the keys."""
    missing = [name for name, value in (
        ("PRIVATE_KEY", private_key_content), ("CLIENT_CERT", client_cert_content),
        ("CA_CERT", ca_cert_content)) if not value]
    if missing:
        raise ValueError(
            f"{dialect} certificate login needs the PRIVATE_KEY, CLIENT_CERT and CA_CERT keys of the "
            f"PRIVATE_KEY_AUTH credential secret; missing: {', '.join(missing)}")


def _write_private_files(prefix: str, files: tuple[tuple[str, str], ...]) -> str:
    """Write each ``(file name, content)`` into a new 0700 directory as a 0600 file.

    Returns the directory; the caller owns its removal. Nothing is left behind on failure."""
    directory = tempfile.mkdtemp(prefix=prefix)
    try:
        for file_name, content in files:
            path = os.path.join(directory, file_name)
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w") as handle:
                handle.write(content)
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return directory


def build_mysql_keypair_connect_args(
        private_key_content: str, *, client_cert_content: str | None,
        ca_cert_content: str | None,
        passphrase: str | None = None) -> tuple[dict[str, object], str]:
    """PyMySQL arguments for a MySQL ``REQUIRE X509`` / ``REQUIRE SUBJECT`` login.

    The client key, client certificate and CA come from the credential secret and are written to
    0600 files in a private directory that the caller removes. The server certificate is always
    verified against the CA and the host name (``ssl_verify_identity``); there is no mode that
    skips either check. A non-empty *passphrase* decrypts an encrypted client key."""
    _require_client_certificate_material("MySQL", private_key_content, client_cert_content, ca_cert_content)
    assert client_cert_content is not None and ca_cert_content is not None
    directory = _write_private_files("mysql_ssl_", (
        ("ca.pem", ca_cert_content), ("client.pem", client_cert_content), ("client.key", private_key_content)))
    connect_args: dict[str, object] = {
        "ssl_ca": os.path.join(directory, "ca.pem"),
        "ssl_cert": os.path.join(directory, "client.pem"),
        "ssl_key": os.path.join(directory, "client.key"),
        "ssl_verify_cert": True,
        "ssl_verify_identity": True,
        "ssl_disabled": False,
    }
    if passphrase:
        connect_args["ssl_key_password"] = passphrase
    return connect_args, directory


def _expected_dt_cache_key(psp_name: str, platform_name: str, workspace_name: str) -> str:
    """Stable, collision-resistant subPath for one PSP/platform/workspace identity.

    The runtime derives published keys here; the generated DAG re-derives the
    same identity before accepting its read-write cache mount. The config row
    supplies the identity too, so this is defense in depth, not row authorization.
    """
    identity = f"psp={psp_name}\nplatform={platform_name}\nworkspace={workspace_name}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    readable_source = f"{psp_name}_{platform_name}_{workspace_name}"
    readable = re.sub(r"[^A-Za-z0-9._-]", "_", readable_source).strip("._-")[:48]
    readable = readable.replace("..", "_") or "dt"
    return f"{readable}__{digest[:32]}"


def _parse_window_time(value: str) -> _dt_time | None:
    parts = value.strip().split(":")
    if len(parts) not in (2, 3):
        return None
    try:
        hour = int(parts[0])
        minute = int(parts[1])
        second = int(parts[2]) if len(parts) == 3 else 0
        return _dt_time(hour, minute, second)
    except ValueError:
        return None


def _parse_window_iso_utc(value: str, default_tz: str) -> _dt_datetime | None:
    raw = value.strip()
    if raw.endswith(("Z", "z")):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = _dt_datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_ZoneInfo(default_tz))
    return parsed.astimezone(_dt_timezone.utc)


def _window_fails_closed(window: object, field: str) -> bool:
    """Log which field made a serialized window unevaluable and treat it as in-window (fail closed)."""
    _maintenance_window_logger.error(
        "Maintenance window %r has an invalid field (%s); treating it as in-window (fail closed). "
        "Lint rejects such windows, so a bad config row must have been written some other way.",
        window, field,
    )
    return True


def is_in_maintenance_window(
    now_utc: _dt_datetime,
    windows: Sequence[object] | None,
) -> bool:
    """Return True if *now_utc* falls inside any serialized maintenance window dict.

    Matches ``MaintenanceWindow.contains`` semantics (half-open ``[start, end)`` in each
    window's IANA timezone, with midnight wrap when ``end < start``). Fails closed
    (returns True) if a serialized window entry is malformed or unparsable so corrupt
    config rows never bypass a blackout.
    """
    if not windows:
        return False
    dt_utc = now_utc.replace(tzinfo=_dt_timezone.utc) if now_utc.tzinfo is None else now_utc.astimezone(_dt_timezone.utc)
    for w in windows:
        if not isinstance(w, Mapping):
            return _window_fails_closed(w, 'window (not a mapping)')
        kind = w.get("kind")
        tz_raw = w.get("timezone", "UTC")
        if not isinstance(tz_raw, str) or not tz_raw.strip():
            return _window_fails_closed(w, 'timezone')
        try:
            tz = _ZoneInfo(tz_raw)
        except Exception:
            return _window_fails_closed(w, 'timezone')
        if kind == "one_off":
            if w.get("days") is not None:
                # The model rejects daysOfWeek on a one-off window; so does the runtime.
                return _window_fails_closed(w, 'days')
            start_at = w.get("start_at")
            end_at = w.get("end_at")
            if not isinstance(start_at, str) or not isinstance(end_at, str):
                return _window_fails_closed(w, 'start_at/end_at')
            s_dt = _parse_window_iso_utc(start_at, tz_raw)
            e_dt = _parse_window_iso_utc(end_at, tz_raw)
            if s_dt is None or e_dt is None or s_dt >= e_dt:
                return _window_fails_closed(w, 'start_at/end_at')
            if s_dt <= dt_utc < e_dt:
                return True
        elif kind == "recurring":
            start_s = w.get("start")
            end_s = w.get("end")
            if not isinstance(start_s, str) or not isinstance(end_s, str):
                return _window_fails_closed(w, 'start/end')
            start_t = _parse_window_time(start_s)
            end_t = _parse_window_time(end_s)
            if start_t is None or end_t is None or start_t == end_t:
                return _window_fails_closed(w, 'start/end')
            raw_days = w.get("days")
            if raw_days is None:
                days = {0, 1, 2, 3, 4, 5, 6}
            elif isinstance(raw_days, list) and len(raw_days) > 0:
                days = set()
                for d in raw_days:
                    if isinstance(d, bool) or not isinstance(d, int) or not (0 <= d <= 6):
                        return _window_fails_closed(w, 'days')
                    days.add(d)
            else:
                return _window_fails_closed(w, 'days')
            local_dt = dt_utc.astimezone(tz)
            local_t = local_dt.time().replace(tzinfo=None)
            dow = (local_dt.weekday() + 1) % 7  # cron numbering: Sun=0..Sat=6
            if start_t < end_t:
                if dow in days and start_t <= local_t < end_t:
                    return True
            else:
                prev_dow = (dow - 1) % 7
                if (dow in days and local_t >= start_t) or (prev_dow in days and local_t < end_t):
                    return True
        else:
            return _window_fails_closed(w, 'kind')
    return False


def build_airflow_schedule(
    schedule_string: str | None,
    schedule_crons: Sequence[str] | None = None,
    schedule_timezone: str | None = None,
) -> object:
    """Resolve DAG schedule config into a plain cron string or Airflow 3 Cron/MultipleCron timetable.

    Plain UTC schedules with no maintenance windows omit ``schedule_timezone`` and remain bare
    cron strings (byte-identical to existing behavior). When ``schedule_timezone`` is explicitly
    provided (including ``"UTC"`` for UTC maintenance windows) or ``schedule_crons`` is present,
    the schedule is pinned to an explicit Airflow timetable so Airflow's ``default_timezone``
    cannot shift the blackout window.
    """
    if schedule_crons:
        crons = list(schedule_crons)
        tz = schedule_timezone or "UTC"
        if len(crons) == 1 and schedule_timezone is None:
            return crons[0]
        from airflow.timetables.trigger import (  # pyright: ignore[reportMissingImports]
            CronTriggerTimetable,
            MultipleCronTriggerTimetable,
        )
        if len(crons) == 1:
            return CronTriggerTimetable(crons[0], timezone=tz)
        return MultipleCronTriggerTimetable(*crons, timezone=tz)
    if schedule_string and schedule_timezone is not None:
        from airflow.timetables.trigger import CronTriggerTimetable  # pyright: ignore[reportMissingImports]
        return CronTriggerTimetable(schedule_string, timezone=schedule_timezone)
    return schedule_string


def create_datatransformer_execution_dag(platform_config: PlatformConfig, dt_config: DataTransformerConfig) -> DAG:
    """Create a DataTransformer execution DAG from configuration - identical to original template"""
    platform_name = platform_config['platform_name']
    workspace_name = dt_config['workspace_name']
    output_datastore_name = dt_config['output_datastore_name']
    trigger_mode = dt_config.get('trigger_mode')
    schedule_string = dt_config.get('schedule_string')
    if trigger_mode == 'cron':
        if not schedule_string:
            raise ValueError(f"DataTransformer {workspace_name} has trigger_mode 'cron' but no schedule_string")
        dag_schedule = build_airflow_schedule(
            schedule_string,
            dt_config.get('schedule_crons'),
            dt_config.get('schedule_timezone'),
        )
    elif trigger_mode == 'inputs':
        # No schedule: the platform's input-trigger evaluator DAG starts this DAG when its inputs are due.
        dag_schedule = None
    elif trigger_mode is None:
        # A row written before trigger_mode existed: a schedule_string meant cron. Keep that meaning so a cron
        # DataTransformer never silently stops while model merge has not yet rewritten its row.
        dag_schedule = build_airflow_schedule(
            schedule_string or None,
            dt_config.get('schedule_crons'),
            dt_config.get('schedule_timezone'),
        )
    else:
        raise ValueError(f"DataTransformer {workspace_name} has unknown trigger_mode {trigger_mode!r}")
    tag_list = dt_config['tags']
    input_asset_specs = build_asset_specs(
        platform_config,
        parse_dataset_refs(dt_config.get('input_dataset_list', [])),
    )
    output_asset_specs = build_asset_specs(
        platform_config,
        [(output_datastore_name, dataset_name)
         for dataset_name in dt_config.get('output_dataset_list', [])],
    )
    input_assets = assets_from_specs(input_asset_specs)
    output_assets = assets_from_specs(output_asset_specs)
    # Every pod in this DT execution exists to materialize the DT's output
    # ingestion stream. That stream is therefore the billing/lineage identity
    # shared by preload, user-code compute, and output ingestion. Workload type
    # remains a separate dimension so transform and merge compute can be
    # reported independently without changing the downstream beneficiary set.
    output_stream_key = dt_config.get('output_stream_key', output_datastore_name)
    output_stream_labels = {}
    if dt_config.get('output_stream_label'):
        output_stream_labels['datasurface.io/ingestion-stream'] = dt_config['output_stream_label']
    dt_pod_labels = dict(output_stream_labels)
    dt_pod_annotations = {
        'datasurface.io/ingestion-stream-key': output_stream_key,
    }
    output_ingestion_labels = dict(output_stream_labels)
    output_ingestion_annotations = {
        'datasurface.io/ingestion-stream-key': output_stream_key,
    }
    # Default arguments for the DAG
    default_args = DATATRANSFORMER_DAG_DEFAULT_ARGS

    # Create the DAG
    dag = DAG(
        datatransformer_dag_id(platform_name, workspace_name),
        default_args=default_args,
        description=f'DataTransformer DAG for {platform_name}__{workspace_name}',
        schedule=dag_schedule,  # The cron schedule, or None for an input-triggered DataTransformer
        max_active_runs=1,
        catchup=False,
        is_paused_upon_creation=False,  # Start unpaused so DAGs are immediately active
        tags=tag_list
    )

    # Credential-free settings shared by every pod in this DAG. Platform git and
    # the event-publish credential are added only on trusted platform pods.
    base_env_vars = [
        k8s.V1EnvVar(name='DATASURFACE_PLATFORM_NAME', value=platform_config['original_platform_name']),
        k8s.V1EnvVar(name='DATASURFACE_NAMESPACE', value=platform_config['namespace_name']),
    ]
    base_env_vars.extend(build_safe_model_loader_env_vars(platform_config))

    # OpenTelemetry OTLP configuration for node-local agent access
    base_env_vars.extend(build_otlp_env_vars(platform_config))

    # Trusted pods use the platform git credential (+ optional private Git CA) for model checkout.
    # The DataTransformer pod does not receive the platform git token: its job reads the compiled
    # model from the read-only git cache and never clones the model repository.
    platform_git_env_vars = secret_manager.getCredential(
        platform_config['git_credential_secret_name'],
        platform_config['git_credential_secret_type']
    )
    if platform_config.get('git_ca_credential_secret_name') and platform_config.get('git_ca_credential_secret_type'):
        platform_git_env_vars.extend(secret_manager.getCredential(
            platform_config['git_ca_credential_secret_name'],
            platform_config['git_ca_credential_secret_type']
        ))

    # Merge credential env vars (for infra/reset/output tasks)
    merge_env_vars = secret_manager.getCredential(
        platform_config['merge_db_credential_secret_name'],
        platform_config['merge_db_credential_secret_type']
    )

    # DataTransformer credential env vars (required for transformer task)
    dt_only_env_vars = []
    if not dt_config.get('dt_credential_secret_name'):
        raise ValueError(f"DataTransformer configuration for workspace {dt_config['workspace_name']} is missing required dt_credential_secret_name")
    
    dt_env_base = dt_config['dt_credential_secret_name']
    dt_type = dt_config['dt_credential_secret_type']
    dt_only_env_vars.extend(secret_manager.getCredential(dt_env_base, dt_type))

    # The transformer's declared code-repository credential, including when its
    # Kubernetes secret is the same object as the platform git credential. The
    # pod clones its code with that declared credential. Pods that also receive
    # platform_git_env_vars keep a single copy via dedupe_env_vars.
    transformer_git_env = []
    if dt_config.get('git_credential_secret_name'):
        transformer_git_env.extend(secret_manager.getCredential(
            dt_config['git_credential_secret_name'],
            dt_config['git_credential_secret_type']
        ))
    if dt_config.get('dt_git_ca_credential_secret_name') and dt_config.get('dt_git_ca_credential_secret_type'):
        transformer_git_env.extend(secret_manager.getCredential(
            dt_config['dt_git_ca_credential_secret_name'],
            dt_config['dt_git_ca_credential_secret_type']
        ))

    # Optional: extra credentials for DataTransformer pods (typed entries: [name, type])
    dt_extra_env_vars = []
    extra_creds = dt_config.get('dt_extra_credentials', [])
    if extra_creds:
        for cred_entry in extra_creds:
            if not isinstance(cred_entry, (list, tuple)) or len(cred_entry) != 2:
                continue
            cred_name, cred_type = cred_entry[0], cred_entry[1]
            dt_extra_env_vars.extend(secret_manager.getCredential(cred_name, cred_type))

    # A generic Spark Connect token belongs only in the user-code task. The
    # model and persisted DAG configuration contain the Secret reference, not
    # the token value; the PySpark handler exposes it to the client library via
    # SPARK_CONNECT_AUTHENTICATE_TOKEN for the duration of the session.
    spark_connect_env_vars = []
    if dt_config.get('spark_connect_credential_secret_name'):
        spark_connect_env_vars.extend(secret_manager.getCredential(
            dt_config['spark_connect_credential_secret_name'],
            dt_config['spark_connect_credential_secret_type']
        ))

    # The PSP merge token is the Databricks Jobs launcher. Yellow emits this pair
    # only for a JavaSpark DT on DatabricksConnect jobCompute. It is mounted on the
    # fence and submit tasks below, whose command is the launcher module. It is not
    # mounted on datatransformer_job. The secret is already in the namespace for
    # trusted SQL pods; this is another mount of that same secret, not a new
    # ExternalSecret entry. Env names match getAsToken: <k8s-name>_TOKEN.
    # Older rows omit the pair. The user-code pod then refuses Jobs calls and
    # tells the operator to regenerate the DAG.
    launcher_enabled = bool(
        dt_config.get('databricks_launcher_credential_secret_name')
        and dt_config.get('databricks_launcher_credential_secret_type'))
    databricks_launcher_env_vars = []
    if launcher_enabled:
        databricks_launcher_env_vars.extend(secret_manager.getCredential(
            dt_config['databricks_launcher_credential_secret_name'],
            dt_config['databricks_launcher_credential_secret_type']
        ))

    # CRG credential env vars (for output ingestion to read from DataTransformer output database)
    crg_env_vars = []
    if dt_config.get('dt_crg_credential_secret_name'):
        crg_env_vars.extend(secret_manager.getCredential(
            dt_config['dt_crg_credential_secret_name'],
            dt_config.get('dt_crg_credential_secret_type', 'USER_PASSWORD')
        ))

    # Event publish credential env vars (for Kafka event publishing)
    event_publish_env_vars = []
    if platform_config.get('event_publish_credential_secret_name'):
        event_publish_env_vars.extend(secret_manager.getCredential(
            platform_config['event_publish_credential_secret_name'],
            platform_config['event_publish_credential_secret_type']
        ))
    if platform_config.get('event_publish_ca_credential_secret_name'):
        event_publish_env_vars.extend(secret_manager.getCredential(
            platform_config['event_publish_ca_credential_secret_name'],
            platform_config['event_publish_ca_credential_secret_type']
        ))

    # Bulk object storage writer credential env vars (for Parquet-on-S3 bulk staging)
    bulk_object_storage_env_vars = []
    if platform_config.get('bulk_object_storage_credential_secret_name'):
        bulk_object_storage_env_vars.extend(secret_manager.getCredential(
            platform_config['bulk_object_storage_credential_secret_name'],
            platform_config['bulk_object_storage_credential_secret_type']
        ))
    if platform_config.get('bulk_encryption_credential_secret_name'):
        bulk_object_storage_env_vars.extend(secret_manager.getCredential(
            platform_config['bulk_encryption_credential_secret_name'],
            platform_config['bulk_encryption_credential_secret_type']
        ))

    dt_bulk_output_env_vars = []
    for name, credential_type in dt_config.get('dt_bulk_output_credentials', []):
        dt_bulk_output_env_vars.extend(secret_manager.getCredential(name, credential_type))

    def dedupe_env_vars(*env_var_lists):
        """Combine and deduplicate environment variables by name"""
        env_dict = {}
        for env_list in env_var_lists:
            for env_var in env_list:
                env_dict[env_var.name] = env_var
        return list(env_dict.values())

    # Final env var sets - deduplicated.
    # HARDLINE credential boundary (ruled 2026-07-03; platform git and event publish
    # removed from the user-code pod 2026-11-14, 1113-DT-POD-PLATFORM-CREDS-IN-ENV):
    # datatransformer_job receives only the credentials the transformer declared
    # (runAs, extra credentials, its code-repository git credential) plus Spark
    # Connect when that transformer uses it, and OTLP. It does not receive the
    # platform git credential, the platform event-publish credential, or the
    # Databricks merge launcher token. Java on Databricks follows the same split
    # as Python: fence and submit are separate tasks, and only those mount the
    # merge token. Their command is the launcher module. Preload, output
    # ingestion, and the failure pod keep their existing SQL merge mount and do
    # not call Jobs. Batch id, the launch request, and user state cross the
    # boundary through the ds_batch_state buffer on the DT execution container.
    infra_env_vars = dedupe_env_vars(base_env_vars, platform_git_env_vars, merge_env_vars, event_publish_env_vars)
    preload_env_vars = dedupe_env_vars(base_env_vars, platform_git_env_vars, merge_env_vars, crg_env_vars, event_publish_env_vars)
    datatransformer_env_vars = dedupe_env_vars(
        base_env_vars, transformer_git_env, dt_only_env_vars, dt_extra_env_vars,
        spark_connect_env_vars, dt_bulk_output_env_vars)
    if launcher_enabled:
        # Tells the run-as task to stage the invocation instead of calling Jobs.
        datatransformer_env_vars.append(k8s.V1EnvVar(
            name='DATASURFACE_DATABRICKS_JAVA_HANDOFF', value='1'))
    # Launcher tasks load the model (platform git) and call Jobs (merge token).
    # They also read the run-as token, and only to resolve current_user.me() and
    # to read or write the ds_batch_state buffer. They do not clone the DT repo.
    # Submit also mounts the DT's declared extraCredentials and bulk writer
    # credentials. Those are the DT's own secrets, resolved in the launcher,
    # and they are not written into the plaintext staged handoff.
    databricks_launcher_fence_env = dedupe_env_vars(
        base_env_vars, platform_git_env_vars, databricks_launcher_env_vars, dt_only_env_vars)
    databricks_launcher_submit_env = dedupe_env_vars(
        base_env_vars, platform_git_env_vars, databricks_launcher_env_vars, dt_only_env_vars,
        dt_extra_env_vars, dt_bulk_output_env_vars)
    if launcher_enabled:
        databricks_launcher_submit_env.append(k8s.V1EnvVar(
            name='DATASURFACE_AIRFLOW_DAG_RUN_ID',
            value='{{ dag_run.run_id }}'))
    datatransformer_env_vars.extend([
        k8s.V1EnvVar(name='DATASURFACE_WORKLOAD_TYPE', value='data-transformer'),
        k8s.V1EnvVar(name='DATASURFACE_INGESTION_STREAM_KEY', value=output_stream_key),
    ])
    output_ingestion_env_vars = dedupe_env_vars(
        base_env_vars, platform_git_env_vars, merge_env_vars, transformer_git_env,
        dt_only_env_vars, crg_env_vars, event_publish_env_vars,
        bulk_object_storage_env_vars, dt_bulk_output_env_vars)

    # Start task
    start_task = EmptyOperator(
        task_id='start_datatransformer',
        dag=dag
    )

    # Git cache mounts (compiled-model-cache only; see git_cache_mounts docstring).
    _vols, _mounts = git_cache_mounts(platform_config.get('git_cache_enabled'))
    dt_git_cache_args = ['--use-git-cache' if platform_config.get('git_cache_enabled') else '--no-use-git-cache']
    dt_git_ca_args = (
        ['--git-ca-certificate-credential-name', platform_config['git_ca_credential_name']]
        if platform_config.get('git_ca_credential_name') else []
    )

    # This DataTransformer's OWN warm code-artifact cache: git-cache-pvc's dt/<key> subPath,
    # mounted read-write ONLY into this DT's own pods, and into no other DT's or pod's mount
    # (0925-GIT-CACHE-RW-MOUNTS). preload_dt_batch_job and output_ingestion_job never clone code
    # artifacts, so they keep only _vols/_mounts above; only datatransformer_job gets this too.
    # dt_cache_key comes from the dynamic DAG config table, written by K8sUtils.derive_dt_cache_key
    # (readable prefix + "__" + a 32-hex-char SHA-256 digest prefix -- see assembly.py). Validate
    # its shape here before it ever reaches a subPath, rather than trust whatever the config row
    # happens to contain (red-team major #5 follow-up, 2026-09-25: dt/<key> is that DT's own
    # writable partition, so a malformed key is a template-authoring bug worth a loud warning,
    # not a silent no-mount).
    # The readable prefix's first character must be alphanumeric (never a leading '.' or '-'):
    # derive_dt_cache_key never emits one (its sanitizer strips leading '.'/'_'/'-'), and a
    # leading '.' is how a "hidden"/dotfile-looking or '..'-prefixed segment would otherwise slip
    # past this validation (red-team minor #7, 2026-09-25) -- kubelet only rejects '..' as a
    # WHOLE path element, not as a prefix of a longer one, so this stays the tighter guard.
    _dt_cache_key = dt_config.get('dt_cache_key')
    if _dt_cache_key is not None and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,47}__[0-9a-f]{32}', _dt_cache_key):
        logging.getLogger(__name__).warning(
            "dt_cache_key %r for workspace %s does not match the derive_dt_cache_key shape; "
            "ignoring it (no warm dt/<key> cache mount for this DataTransformer)",
            _dt_cache_key, workspace_name)
        _dt_cache_key = None
    elif _dt_cache_key is None and platform_config.get('git_cache_enabled'):
        logging.getLogger(__name__).warning(
            "git_cache_enabled is set but no dt_cache_key is configured for workspace %s; "
            "this DataTransformer gets no warm code-artifact cache", workspace_name)
    _dt_code_cache_volumes: list = []
    _dt_code_cache_mounts: list = []
    _dt_code_cache_args: list = []
    if _dt_cache_key is not None:
        # A shape-valid key is still only trusted if it is THIS DataTransformer's own key.
        _original_platform_name = platform_config.get('original_platform_name')
        _own_dt_cache_key = (
            _expected_dt_cache_key("Demo_PSP", str(_original_platform_name), workspace_name)
            if _original_platform_name else None)
        if _dt_cache_key != _own_dt_cache_key:
            logging.getLogger(__name__).warning(
                "dt_cache_key %r for workspace %s is not this DataTransformer's own key; "
                "ignoring it (no warm dt/<key> cache mount for this DataTransformer)",
                _dt_cache_key, workspace_name)
            _dt_cache_key = None
    if platform_config.get('git_cache_enabled') and _dt_cache_key:
        _dt_code_cache_volumes = [
            k8s.V1Volume(
                name='dt-code-cache',
                persistent_volume_claim=k8s.V1PersistentVolumeClaimVolumeSource(
                    claim_name='git-cache-pvc'
                )
            )
        ]
        _dt_code_cache_mounts = [
            k8s.V1VolumeMount(
                name='dt-code-cache',
                mount_path='/cache/git-cache',
                sub_path='dt/' + _dt_cache_key,
                read_only=False,
            )
        ]
        _dt_code_cache_args = ['--code-cache-path', '/cache/git-cache']

    # Only an input-triggered DataTransformer's preload takes --trigger-gate. Airflow runtime Jinja, rendered per run:
    # only a run the input evaluator started (conf.triggered_by, DT_INPUT_EVALUATOR_TRIGGERED_BY) re-checks that the
    # DataTransformer is still due. Every other start (manual or external trigger, the DT's own reschedule) runs
    # unconditionally. A cron or legacy row keeps the pre-gate preload argv: during an upgrade its preload pod can
    # still run an older image, whose parser rejects the option. 'none' is the parser default.
    dt_trigger_gate_args = [
        '--trigger-gate', "{{ 'inputs' if (dag_run.conf or {}).get('triggered_by') == 'input_evaluator' else 'none' }}",
    ] if trigger_mode == 'inputs' else []

    # Preload task: merge-credentialed pod that allocates/resets the batch on the merge DB
    # and stages the DT batch context (batch id, previous committed user state, last
    # committed model version) into the ds_batch_state buffer on the DT execution
    # container. The datatransformer_job pod below never touches the merge database.
    preload_dt_batch_job = build_pod_operator(
        task_id='preload_dt_batch_job',
        name=dt_config.get('dt_preload_pod_name') or f"{platform_name}-{workspace_name.replace('_', '-')}-dt-preload",
        namespace=platform_config['namespace_name'],
        image=platform_config['datasurface_docker_image'],
        cmds=['python', '-m', 'datasurface.entrypoints.transformerjob'],
        arguments=[
            '--platform-name', platform_config['original_platform_name'],
            '--workspace-name', workspace_name,
            '--operation', 'preload-dt-batch',
        ] + dt_trigger_gate_args + [
            '--git-repo-path', '/cache/git-cache',  # Use cache mount path
            '--git-repo-type', platform_config['git_repo_type'],
            '--git-repo-url', platform_config['git_repo_url'],
            '--git-repo-owner', platform_config['git_repo_owner'],
            '--git-repo-name', platform_config['git_repo_repo_name'],
            '--git-repo-branch', platform_config['git_repo_branch'],
            '--git-platform-repo-credential-name', platform_config['git_credential_name'],
            '--rte-name', 'demo',
            '--max-cache-age-minutes', str(platform_config['git_cache_max_age_minutes'])
        ] + dt_git_ca_args \
          + (['--git-release-selector-hex', platform_config['git_release_selector']] if platform_config.get('git_release_selector') else []) \
          + dt_git_cache_args,
        env_vars=preload_env_vars,
        image_pull_policy='IfNotPresent',
        # The preload is trusted platform code: resetBatchState allocates or
        # resets the output stream batch under the Kubernetes execution lease.
        # Use the same narrow lease-only identity as the ingestion writers.
        service_account_name=LOCK_POD_SERVICE_ACCOUNT,
        automount_service_account_token=True,
        volumes=_vols,
        volume_mounts=_mounts,
        git_ca_secret_names=[platform_config.get('git_ca_credential_secret_name')],
        # check_result consults this task's XCom result code when its state is transiently None.
        do_xcom_push=True,
        resources=pod_resources_from_limits(
            {},
            {'requested_memory': '256Mi', 'requested_cpu': '100m', 'limits_memory': '1Gi', 'limits_cpu': '1000m'}
        ),
        dag=dag,
        workload_type='data-transformer',
        labels=dt_pod_labels,
        annotations=dt_pod_annotations,
        priority_weight=dt_config.get('priority', 0),
        weight_rule='absolute',
        execution_timeout=JOB_EXECUTION_TIMEOUT,
        active_deadline_seconds=job_pod_active_deadline_seconds(JOB_EXECUTION_TIMEOUT, dt_config, platform_config),
    )

    # DataTransformer job - reads its batch id and state from the ds_batch_state buffer
    # staged by preload_dt_batch_job. This pod runs user code (Python import, PySpark
    # import, or the Java JAR class check) and never receives the merge launcher token.
    # Java on Databricks stages a launch request here; the tasks below call Jobs.
    # Use dbt-specific docker image if code_artifact_type is 'dbt', otherwise use default datasurface image
    dt_docker_image = dt_config.get('docker_image', platform_config['datasurface_docker_image'])
    datatransformer_job = build_pod_operator(
        task_id='datatransformer_job',
        name=dt_config.get('dt_job_pod_name') or f"{platform_name}-{workspace_name.replace('_', '-')}-dt-job",
        namespace=platform_config['namespace_name'],
        image=dt_docker_image,
        cmds=['python', '-m', 'datasurface.entrypoints.transformerjob'],
        arguments=[
            '--platform-name', platform_config['original_platform_name'],
            '--workspace-name', workspace_name,
            '--operation', 'run-datatransformer',
            '--working-folder', '/workspace/datatransformer',
            '--git-repo-path', '/cache/git-cache',  # Use cache mount path
            '--git-repo-type', platform_config['git_repo_type'],
            '--git-repo-url', platform_config['git_repo_url'],
            '--git-repo-owner', platform_config['git_repo_owner'],
            '--git-repo-name', platform_config['git_repo_repo_name'],
            '--git-repo-branch', platform_config['git_repo_branch'],
            '--git-platform-repo-credential-name', platform_config['git_credential_name'],
            '--rte-name', 'demo',
            '--max-cache-age-minutes', str(platform_config['git_cache_max_age_minutes'])  # Cache freshness threshold
        ] + (['--git-release-selector-hex', platform_config['git_release_selector']] if platform_config.get('git_release_selector') else []) \
          + dt_git_cache_args \
          + _dt_code_cache_args,
        env_vars=datatransformer_env_vars,
        image_pull_policy='IfNotPresent',
        volumes=_vols + _dt_code_cache_volumes + [
            k8s.V1Volume(
                name='datatransformer-workspace',
                empty_dir=k8s.V1EmptyDirVolumeSource()
            )
        ],
        volume_mounts=_mounts + _dt_code_cache_mounts + [
            k8s.V1VolumeMount(
                name='datatransformer-workspace',
                mount_path='/workspace/datatransformer',
                read_only=False
            )
        ],
        resources=pod_resources_from_limits(
            dt_config.get('job_limits', {}),
            {'requested_memory': '512Mi', 'requested_cpu': '200m', 'limits_memory': '2Gi', 'limits_cpu': '1000m'}
        ),
        dag=dag,
        workload_type='data-transformer',
        labels=dt_pod_labels,
        annotations=dt_pod_annotations,
        priority_weight=dt_config.get('priority', 0),
        weight_rule='absolute',
        # check_result consults this task's XCom result code when its state is transiently None.
        do_xcom_push=True,
        # Like the ingestion pod: on a low-latency platform the DataTransformer pod runs a continuous
        # `while True` loop (transformerjob), so a fixed timeout would kill a healthy pod on a clock.
        # Bounded (batch) platforms keep the finite default.
        execution_timeout=None if LOW_LATENCY_CONTINUOUS_INGESTION else JOB_EXECUTION_TIMEOUT,
        active_deadline_seconds=job_pod_active_deadline_seconds(
            None if LOW_LATENCY_CONTINUOUS_INGESTION else JOB_EXECUTION_TIMEOUT, dt_config, platform_config),
        inlets=input_assets,
        git_ca_secret_names=[
            platform_config.get('git_ca_credential_secret_name'),
            dt_config.get('dt_git_ca_credential_secret_name'),
        ],
        git_ca_init_image=platform_config['datasurface_docker_image'],
        # User code keeps its image's own trust store; only Git gets the combined bundle.
        git_ca_git_only=True,
    )

    # Java Databricks only. Same pod operator and naming as the other DT tasks.
    # fence runs before the user-code task resets outputs. submit runs after that
    # task has checked the JAR and staged the invocation. Neither command is
    # run-datatransformer, and neither pod mounts the DT code cache.
    databricks_launcher_fence_job = None
    databricks_launcher_job = None
    if launcher_enabled:
        def databricks_launcher_arguments(phase):
            return [
                '--phase', phase,
                '--platform-name', platform_config['original_platform_name'],
                '--workspace-name', workspace_name,
                '--working-folder', '/tmp/databricks-launcher',
                '--git-repo-path', '/cache/git-cache',
                '--git-repo-type', platform_config['git_repo_type'],
                '--git-repo-url', platform_config['git_repo_url'],
                '--git-repo-owner', platform_config['git_repo_owner'],
                '--git-repo-name', platform_config['git_repo_repo_name'],
                '--git-repo-branch', platform_config['git_repo_branch'],
                '--git-platform-repo-credential-name', platform_config['git_credential_name'],
                '--rte-name', 'demo',
                '--max-cache-age-minutes', str(platform_config['git_cache_max_age_minutes']),
            ] + (['--git-ca-certificate-credential-name', platform_config['git_ca_credential_name']] if platform_config.get('git_ca_credential_name') else []) \
              + (['--git-release-selector-hex', platform_config['git_release_selector']] if platform_config.get('git_release_selector') else []) \
              + dt_git_cache_args

        def databricks_launcher_operator(task_id, pod_name, phase, task_env):
            return build_pod_operator(
                task_id=task_id,
                name=pod_name,
                namespace=platform_config['namespace_name'],
                image=platform_config['datasurface_docker_image'],
                cmds=['python', '-m', 'datasurface.entrypoints.databricks_java_launcher'],
                arguments=databricks_launcher_arguments(phase),
                env_vars=task_env,
                image_pull_policy='IfNotPresent',
                volumes=_vols,
                volume_mounts=_mounts,
                git_ca_secret_names=[platform_config.get('git_ca_credential_secret_name')],
                do_xcom_push=True,
                resources=pod_resources_from_limits(
                    dt_config.get('job_limits', {}),
                    {'requested_memory': '512Mi', 'requested_cpu': '200m', 'limits_memory': '2Gi', 'limits_cpu': '1000m'}
                ),
                dag=dag,
                workload_type='platform-control',
                labels=dt_pod_labels,
                annotations=dt_pod_annotations,
                priority_weight=dt_config.get('priority', 0),
                weight_rule='absolute',
                execution_timeout=JOB_EXECUTION_TIMEOUT,
                active_deadline_seconds=job_pod_active_deadline_seconds(
                    JOB_EXECUTION_TIMEOUT, dt_config, platform_config),
            )

        databricks_launcher_fence_job = databricks_launcher_operator(
            'databricks_launcher_fence_job',
            dt_config.get('dt_databricks_launcher_fence_pod_name')
            or f"{platform_name}-{workspace_name.replace('_', '-')}-dt-dbx-fence",
            'fence',
            databricks_launcher_fence_env,
        )
        databricks_launcher_job = databricks_launcher_operator(
            'databricks_launcher_job',
            dt_config.get('dt_databricks_launcher_pod_name')
            or f"{platform_name}-{workspace_name.replace('_', '-')}-dt-dbx-launch",
            'submit',
            databricks_launcher_submit_env,
        )

    # Output ingestion job as a task within the transformer DAG - only runs if datatransformer succeeds
    output_ingestion_job = build_pod_operator(
        task_id='output_ingestion_job',
        name=dt_config.get('output_job_pod_name') or f"{platform_name}-{output_datastore_name.replace('_', '-')}-output-job",
        namespace=platform_config['namespace_name'],
        image=platform_config['datasurface_docker_image'],
        # cr-F4: one retry, only for classified-transient failures.
        transient_retry=True,
        cmds=['python', '-m', 'datasurface.entrypoints.jobs'],
        arguments=[
            '--platform-name', platform_config['original_platform_name'],
            '--operation', 'snapshot-merge',
            '--store-name', output_datastore_name,
            '--git-repo-path', '/cache/git-cache',  # Use cache mount path
            '--git-repo-type', platform_config['git_repo_type'],
            '--git-repo-url', platform_config['git_repo_url'],
            '--git-repo-owner', platform_config['git_repo_owner'],
            '--git-repo-name', platform_config['git_repo_repo_name'],
            '--git-repo-branch', platform_config['git_repo_branch'],
            '--git-platform-repo-credential-name', platform_config['git_credential_name'],
            '--rte-name', 'demo',
            '--max-cache-age-minutes', str(platform_config['git_cache_max_age_minutes'])  # Cache freshness threshold
        ] + dt_git_ca_args \
          + (['--git-release-selector-hex', platform_config['git_release_selector']] if platform_config.get('git_release_selector') else []) \
          + dt_git_cache_args,
        env_vars=output_ingestion_env_vars,
        image_pull_policy='IfNotPresent',
        service_account_name=LOCK_POD_SERVICE_ACCOUNT,
        automount_service_account_token=True,
        volumes=_vols,
        volume_mounts=_mounts,
        # This task's result code drives the check_result branch; the pod publishes it via
        # the XCom sidecar so the branch does not depend on executor-local log files.
        do_xcom_push=True,
        trigger_rule='all_success',  # Only run if datatransformer_job succeeds
        resources=pod_resources_from_limits(
            dt_config.get('output_job_limits', {}),
            {'requested_memory': '256Mi', 'requested_cpu': '100m', 'limits_memory': '1Gi', 'limits_cpu': '1000m'}
        ),
        dag=dag,
        workload_type='ingestion',
        labels=output_ingestion_labels,
        annotations=output_ingestion_annotations,
        priority_weight=dt_config.get('priority', 0),
        weight_rule='absolute',
        # The output-ingestion pod (jobs.py) also runs a continuous loop on a low-latency platform, so
        # give it the same exemption as the ingestion and DT pods. Finite on bounded platforms.
        execution_timeout=None if LOW_LATENCY_CONTINUOUS_INGESTION else JOB_EXECUTION_TIMEOUT,
        # The output store's own ingestion hint override (output_job_pod_active_deadline_seconds) wins
        # over the platform value in the same row.
        active_deadline_seconds=job_pod_active_deadline_seconds(
            None if LOW_LATENCY_CONTINUOUS_INGESTION else JOB_EXECUTION_TIMEOUT,
            {JOB_POD_ACTIVE_DEADLINE_CONFIG_KEY: dt_config['output_job_pod_active_deadline_seconds']}
            if 'output_job_pod_active_deadline_seconds' in dt_config else {},
            dt_config, platform_config),
        git_ca_secret_names=[platform_config.get('git_ca_credential_secret_name')],
    )

    # Trusted failure publisher. The user-code pod has no event-publish credential,
    # so dt_failed is published here, only after an upstream DataTransformer task
    # fails. It does not run user code. It is upstream of check_result so a
    # successful publish is not a leaf that would leave a failed DAG green. It is
    # not a critical task: the DataTransformer failure already fails the run.
    # One upstream uses all_failed, which Airflow 3.3 evaluates itself. The
    # launcher has several upstreams, and Airflow 3.3 has no all-done-and-one-failed
    # rule, so that path waits with all_done and skips inside the task when none failed.
    publish_dt_failure_event = build_pod_operator(
        task_id='publish_dt_failure_event',
        name=f"{platform_name}-{workspace_name.replace('_', '-')}-dt-failure",
        namespace=platform_config['namespace_name'],
        image=platform_config['datasurface_docker_image'],
        cmds=['python', '-m', 'datasurface.entrypoints.transformerjob'],
        arguments=[
            '--platform-name', platform_config['original_platform_name'],
            '--workspace-name', workspace_name,
            '--operation', 'publish-dt-failure',
            '--git-repo-path', '/cache/git-cache',
            '--git-repo-type', platform_config['git_repo_type'],
            '--git-repo-url', platform_config['git_repo_url'],
            '--git-repo-owner', platform_config['git_repo_owner'],
            '--git-repo-name', platform_config['git_repo_repo_name'],
            '--git-repo-branch', platform_config['git_repo_branch'],
            '--git-platform-repo-credential-name', platform_config['git_credential_name'],
            '--rte-name', 'demo',
            '--max-cache-age-minutes', str(platform_config['git_cache_max_age_minutes'])
        ] + dt_git_ca_args \
          + (['--git-release-selector-hex', platform_config['git_release_selector']] if platform_config.get('git_release_selector') else []) \
          + dt_git_cache_args,
        env_vars=preload_env_vars,
        image_pull_policy='IfNotPresent',
        volumes=_vols,
        volume_mounts=_mounts,
        git_ca_secret_names=[platform_config.get('git_ca_credential_secret_name')],
        trigger_rule='all_done' if launcher_enabled else 'all_failed',
        pre_execute=skip_publish_dt_failure_unless_upstream_failed if launcher_enabled else skip_publish_dt_failure_unless_gate_open,
        resources=pod_resources_from_limits(
            {},
            {'requested_memory': '256Mi', 'requested_cpu': '100m', 'limits_memory': '1Gi', 'limits_cpu': '1000m'}
        ),
        dag=dag,
        workload_type='platform-control',
        labels=dt_pod_labels,
        annotations=dt_pod_annotations,
        priority_weight=dt_config.get('priority', 0),
        weight_rule='absolute',
        execution_timeout=JOB_EXECUTION_TIMEOUT,
        active_deadline_seconds=job_pod_active_deadline_seconds(JOB_EXECUTION_TIMEOUT, dt_config, platform_config),
    )

    # NOT_DUE gate between the preload and the DataTransformer pod. A falsy result skips only its DIRECT downstream
    # task (ignore_downstream_trigger_rules=False): datatransformer_job. output_ingestion_job (all_success) is then
    # skipped by its own trigger rule, and check_result (all_done) still runs and routes the run to wait_for_trigger.
    input_trigger_gate = ShortCircuitOperator(
        task_id='input_trigger_gate',
        python_callable=preload_was_due,
        op_kwargs={'preload_task_id': 'preload_dt_batch_job'},
        ignore_downstream_trigger_rules=False,
        dag=dag,
    )

    # Branch operator to determine next action (after output ingestion completes)
    branch = BranchPythonOperator(
        task_id='check_result',
        python_callable=determine_next_action,
        op_kwargs={
            'task_id_suffix': 'job',
            'result_task_id': 'output_ingestion_job',
            'critical_task_ids': (
                ['preload_dt_batch_job', 'databricks_launcher_fence_job', 'datatransformer_job',
                 'databricks_launcher_job', 'output_ingestion_job']
                if launcher_enabled else
                ['preload_dt_batch_job', 'datatransformer_job', 'output_ingestion_job']
            ),
            'failure_task_id': 'record_datatransformer_failure',
            # The preload's NOT_DUE result ends the run green (see determine_next_action).
            'not_due_task_id': 'preload_dt_batch_job',
            # Pre-asset config rows carry no output_dataset_list; the branch must then
            # skip publish_asset_events or the outlet check fails a successful run.
            'publish_assets_enabled': bool(output_asset_specs),
            'maintenance_windows': dt_config.get('maintenance_windows'),
        },
        dag=dag,
        trigger_rule='all_done'  # Run after pod failures so the DAG can finalize cleanly
    )

    def record_datatransformer_failure(**context):
        ti = context['ti']
        reason = ti.xcom_pull(task_ids='check_result', key='failure_reason')
        # Stamp attempt end so the input-trigger evaluator measures back-off from failure, not preload start.
        try:
            Variable.set(
                dt_attempt_ended_variable_key(context['dag'].dag_id),
                datetime.now(timezone.utc).isoformat(),
            )
        except Exception as stamp_err:
            _logger.warning(
                f"Could not stamp DT attempt end Variable for {context['dag'].dag_id}: {stamp_err}"
            )
        raise Exception(
            "DataTransformer DAG failed. Original pod/task logs remain on the failed task. "
            + f"Reason: {reason or 'unknown failure'}"
        )

    failure = PythonOperator(
        task_id='record_datatransformer_failure',
        python_callable=record_datatransformer_failure,
        trigger_rule='none_failed_min_one_success',
        dag=dag
    )

    # Cleanup task - check for failures and propagate to fail the DAG run
    # Airflow 3.x Bug Workaround: DAG runs show as success if final leaf task succeeds,
    # even when upstream tasks failed. We must explicitly check and raise an exception.
    def cleanup_and_check_failures(**context):
        # Airflow 3.x: Check if branch task (check_result) ran successfully
        # We use an explicit XCom key 'branch_success' pushed by determine_next_action
        ti = context['ti']
        
        # Check for our explicit success marker pushed by the branch task
        branch_success = ti.xcom_pull(task_ids='check_result', key='branch_success')
        
        terminal_decision = ti.xcom_pull(
            task_ids='check_result', key='terminal_decision'
        )
        if (
            branch_success is True
            and terminal_decision in ('reschedule_immediately', 'wait_for_trigger')
        ):
            # Result parsing, optional Asset publication, and the selected terminal action
            # all completed. The cleanup trigger rule runs only after one terminal action
            # succeeds and neither terminal action fails.
            clear_dt_attempt_ended_after_success(ti, context['dag'].dag_id)
            return "Cleanup complete - DAG succeeded"
        
        # Branch didn't run or didn't push success marker - critical tasks must have failed
        failure_reason = ti.xcom_pull(task_ids='check_result', key='failure_reason')
        raise Exception(
            "DataTransformer DAG failed - critical tasks (datatransformer_job or output_ingestion_job) "
            + f"did not complete successfully. Check task logs for details. Reason: {failure_reason or 'unknown failure'}; "
            + f"terminal_task={terminal_decision or 'unknown'}"
        )

    # Airflow 3.x: provide_context removed - context always provided
    # This join runs only after a terminal success; failures propagate as upstream_failed.
    cleanup_batch_id = PythonOperator(
        task_id='cleanup_dt_batch_id',
        python_callable=cleanup_and_check_failures,
        dag=dag,
        trigger_rule='none_failed_min_one_success'
    )

    # Reschedule immediately for continuous processing
    reschedule = TriggerDagRunOperator(
        task_id='reschedule_immediately',
        trigger_dag_id=datatransformer_dag_id(platform_name, workspace_name),
        conf={'triggered_by': 'reschedule'},
        trigger_rule='none_failed_min_one_success',
        dag=dag
    )

    # Wait for next external trigger
    wait = EmptyOperator(
        task_id='wait_for_trigger',
        trigger_rule='none_failed_min_one_success',
        dag=dag
    )

    publish_assets = PythonOperator(
        task_id='publish_asset_events',
        python_callable=publish_committed_asset_events,
        op_kwargs={
            'result_task_id': 'output_ingestion_job',
            'expected_asset_specs': output_asset_specs,
        },
        outlets=output_assets,
        dag=dag,
    )

    route_after_asset_publish = BranchPythonOperator(
        task_id='route_after_asset_publish',
        python_callable=choose_next_action_after_asset_publish,
        op_kwargs={'branch_task_id': 'check_result'},
        dag=dag,
    )

    route_without_asset_publish = BranchPythonOperator(
        task_id='route_without_asset_publish',
        python_callable=choose_next_action_after_asset_publish,
        op_kwargs={'branch_task_id': 'check_result'},
        dag=dag,
    )

    # Define task dependencies
    dt_maint_gate_windows = dt_config.get('maintenance_gate_windows')
    if dt_maint_gate_windows:
        dt_maintenance_gate = ShortCircuitOperator(
            task_id='maintenance_window_gate',
            python_callable=lambda _windows=dt_maint_gate_windows: not is_in_maintenance_window(
                datetime.now(timezone.utc), _windows
            ),
            dag=dag,
        )
        start_task >> dt_maintenance_gate >> preload_dt_batch_job
    else:
        start_task >> preload_dt_batch_job

    # Sequential execution with proper failure handling:
    # - datatransformer_job only runs once the batch context is preloaded, and the preload did not end the run
    #   as NOT_DUE (input_trigger_gate)
    # - Java Databricks inserts fence before that pod and submit between it and output ingestion
    # - output_ingestion_job only runs if its upstream succeeds (trigger_rule='all_success')
    # - branch runs after all complete (either success path or failure path)
    preload_dt_batch_job >> input_trigger_gate
    if launcher_enabled:
        input_trigger_gate >> databricks_launcher_fence_job >> datatransformer_job
        datatransformer_job >> databricks_launcher_job >> output_ingestion_job
        [databricks_launcher_fence_job, datatransformer_job, databricks_launcher_job] >> publish_dt_failure_event
    else:
        input_trigger_gate >> datatransformer_job
        datatransformer_job >> output_ingestion_job
        datatransformer_job >> publish_dt_failure_event
    [preload_dt_batch_job, datatransformer_job, output_ingestion_job, publish_dt_failure_event] >> branch
    branch >> [route_without_asset_publish, publish_assets]
    route_without_asset_publish >> [reschedule, wait, failure]
    publish_assets >> route_after_asset_publish
    route_after_asset_publish >> [reschedule, wait, failure]
    [reschedule, wait] >> cleanup_batch_id

    return dag

@_with_dag_publication
def load_datatransformer_configurations(config: PlatformConfig):
    """Load DataTransformer configurations from database and create DAG objects - identical to original template"""
    generated_dags = {}

    try:
        import sqlalchemy
        from sqlalchemy import create_engine, text
        from sqlalchemy.engine import URL

        # Create database connection using helper
        engine = build_merge_engine_from_env(config)
        if engine is None:
            expected_user, expected_pwd = get_merge_env_names(config)
            # Do NOT return {} here: an empty desired set makes sync_dag_lifecycle remove every
            # dynamic DAG (drop to 1). Raise instead so the enclosing handler re-raises and the
            # sync is skipped, preserving existing DAGs until creds reappear — same contract as a
            # transient read failure. Only a successful read of 0 active rows legitimately yields {}.
            raise RuntimeError(f"Missing Merge SQL credentials in environment variables: {expected_user}, {expected_pwd}")

        try:
            # Read from the platform-specific airflow_datatransformer table
            # dag_id is now the primary key for direct lookup
            # Shard filter ensures each DAG file only loads its assigned DAGs
            config = _publication_platform_config(engine, config)
            table_name = config['phys_datatransformer_table_name']
            rows = _publication_rows(engine, table_name)
        finally:
            # Always dispose the engine to prevent connection pool leaks
            engine.dispose()

        def _log_and_build_dt_dag(platform_config: dict, dt_cfg: dict):
            # Log scheduling mode for debugging (only during discovery)
            # workspace_name is stored in config_json for job parameters
            workspace_name = dt_cfg.get('workspace_name', 'unknown')
            if not _silent_mode:
                schedule_string = dt_cfg.get('schedule_string')
                if schedule_string:
                    print(f"Creating scheduled DataTransformer DAG for {workspace_name} with schedule: {schedule_string}")
                else:
                    print(f"Creating unscheduled DataTransformer DAG for {workspace_name} "
                          + f"(trigger_mode={dt_cfg.get('trigger_mode')})")
            return create_datatransformer_execution_dag(platform_config, dt_cfg)

        # Map rows to DAGs using shared helper
        # dag_id is stored directly in the table, no need to reconstruct
        desired = map_rows_to_dags(
            rows,
            lambda r: (
                r[0],  # dag_id is the first column
                _log_and_build_dt_dag(config, json.loads(r[1]))
            )
        )

        generated_dags.update(desired)
        return generated_dags

    except Exception as e:
        # Re-raise (don't collapse to {}) so a transient read failure preserves existing DAGs
        # instead of removing them. See fetch_rows / load_platform_configurations.
        print(f"Error loading DataTransformer configurations: {e}")
        _logger.error(f"Error loading DataTransformer configurations: {e}")
        raise

@_with_dag_publication
def sync_datatransformer_dags(config: PlatformConfig, **context):
    """Synchronize dynamic DataTransformer DAGs with database configuration - identical to original template"""
    platform_name = config['platform_name']
    
    def log_info(msg):
        _logger.info(msg)
        print(msg)

    try:
        log_info("=" * 80)
        log_info("🏭 DATATRANSFORMER FACTORY DAG EXECUTION STARTED")
        log_info("=" * 80)
        log_info(f"🔧 Platform: {platform_name}")
        log_info(f"🗃️  DataTransformer Table: {config['phys_datatransformer_table_name']}")
        log_info("=" * 80)

        # Step 1: Load current configuration from database
        log_info("📊 LOADING DATATRANSFORMER CONFIGURATIONS FROM DATABASE")
        log_info("=" * 60)

        current_dags = load_datatransformer_configurations(config)
        log_info(f"📈 Found {len(current_dags)} DAG configurations in database")

        # Step 2: Compare with existing DAGs in globals
        # Get existing DataTransformer-related DAGs using naming convention
        # (output ingestion is a task of the _datatransformer DAG, not a DAG of its own)
        existing_dt_dags = {k: v for k, v in globals().items()
                           if k.endswith('_datatransformer')}

        current_dag_ids = set(current_dags.keys())
        existing_dag_ids = set(existing_dt_dags.keys())

        to_create = current_dag_ids - existing_dag_ids
        to_remove = existing_dag_ids - current_dag_ids
        to_update = current_dag_ids & existing_dag_ids

        log_info(f"🆕 DAGs to CREATE: {len(to_create)}")
        log_info(f"🗑️  DAGs to REMOVE: {len(to_remove)}")
        log_info(f"🔄 DAGs to UPDATE: {len(to_update)}")

        # Step 3: Execute lifecycle changes via shared helper
        sync_dag_lifecycle(existing_dt_dags, current_dags, log_info)

        total_changes = len(to_remove) + len(to_create) + len(to_update)
        log_info(f"📊 TOTAL CHANGES: {total_changes}")
        log_info(f"📊 ACTIVE DATATRANSFORMER DAGS: {len(current_dags)}")

        summary = f"✅ DataTransformer Lifecycle complete: -{len(to_remove)} +{len(to_create)} ~{len(to_update)} = {len(current_dags)} active DAGs"
        return summary

    except Exception as e:
        _logger.error(f"❌ DATATRANSFORMER FACTORY DAG EXECUTION FAILED: {str(e)}")
        raise Exception(f"❌ DataTransformer Factory DAG failed: {str(e)}")

def create_datatransformer_factory_dag(config: PlatformConfig) -> DAG:
    """Create a datatransformer factory DAG from configuration - identical to datatransformer_factory_dag.py.j2"""
    platform_name = config['platform_name']

    # Create the factory DAG for DataTransformers
    factory_default_args = {
        'owner': 'datasurface',
        'depends_on_past': False,
        'start_date': datetime(2025, 1, 1),
        'email_on_failure': True,
        'email_on_retry': False,
        'retries': 1,
        'retry_delay': timedelta(minutes=5),
        'priority_weight': SYSTEM_DAG_PRIORITY_WEIGHT,
        'weight_rule': SYSTEM_DAG_WEIGHT_RULE,
    }

    factory_dag = DAG(
        f'{platform_name}_datatransformer_factory',
        default_args=factory_default_args,
        description=f'DataTransformer Dynamic DAG Factory for {platform_name}',
        schedule='*/5 * * * *',  # Run every 5 minutes to sync configurations
        catchup=False,
        max_active_runs=1,
        tags=['datasurface', 'datatransformer_factory', 'factory', platform_name],
        is_paused_upon_creation=False  # Start unpaused so DAG is immediately active
    )

    # Create the factory task
    # Airflow 3.x: provide_context removed - context always provided
    sync_task = PythonOperator(
        task_id='sync_datatransformer_dags',
        python_callable=lambda **context: sync_datatransformer_dags(config, **context),
        priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
        weight_rule=SYSTEM_DAG_WEIGHT_RULE,
        dag=factory_dag
    )

    # Also execute once during DAG discovery for immediate availability
    try:
        initial_dags = load_datatransformer_configurations(config)
        for dag_id, dag_object in initial_dags.items():
            globals()[dag_id] = dag_object
    except Exception as e:
        # Re-raise so the parse fails and Airflow retains the prior DAGs (see ingestion discovery).
        print(f"Warning: Failed to load initial DataTransformer DAGs during discovery: {e}")
        _logger.error(f"Failed to load initial DataTransformer DAGs during discovery: {e}")
        raise

    return factory_dag

def create_dc_reconcile_dag(config: dict) -> DAG:
    """Create a DC reconcile DAG from configuration - reconciles all workspaces on a specific DataContainer"""
    psp_name = config['psp_name']
    data_container_name = config['data_container_name']
    schedule_string = config['schedule_string']
    sources = config.get('sources', [])
    tag_list = config.get('tags', ['datasurface', 'reconcile', 'dc_reconcile'])
    # Reconcile needs a workload-specific budget as models grow. Keep it
    # independent of ingestion/CQRS limits; a Kubernetes deadline also
    # terminates the pod when the worker's watch is wedged.
    timeout_minutes = float(config.get(
        'reconcile_execution_timeout_minutes',
        os.environ.get('DATASURFACE_RECONCILE_EXECUTION_TIMEOUT_MINUTES', '60')))
    if not 0 < timeout_minutes < float('inf'):
        raise ValueError('reconcile_execution_timeout_minutes must be finite and greater than zero')
    try:
        reconcile_execution_timeout = timedelta(minutes=timeout_minutes)
        # Include both bounded attempts, their retry delay, and fifteen minutes
        # of scheduler grace. Task timeouts also bound manual runs.
        reconcile_dagrun_timeout = 2 * reconcile_execution_timeout + timedelta(minutes=20)
    except OverflowError as exc:
        raise ValueError('reconcile_execution_timeout_minutes is too large for task/run deadlines') from exc
    if reconcile_execution_timeout < timedelta(seconds=1):
        raise ValueError('reconcile_execution_timeout_minutes must allow at least one second')

    # Create unique DAG ID
    dag_id = config.get('dag_id') or f"{psp_name}_{data_container_name}_reconcile"

    # Default arguments for DC reconcile DAGs
    default_args = {
        'owner': 'datasurface',
        'depends_on_past': False,
        'start_date': datetime(2025, 1, 1),
        'email_on_failure': True,
        'email_on_retry': False,
        'retries': 1,  # Allow one retry for reconcile
        'retry_delay': timedelta(minutes=5),
    }

    # Create the DAG
    reconcile_schedule = build_airflow_schedule(
        schedule_string,
        config.get('schedule_crons'),
        config.get('schedule_timezone'),
    )
    dag = DAG(
        dag_id,
        default_args=default_args,
        description=f'DC reconcile DAG for {psp_name}/{data_container_name} (sources: {", ".join(sources)})',
        schedule=reconcile_schedule,
        catchup=False,
        max_active_runs=1,
        dagrun_timeout=reconcile_dagrun_timeout,
        tags=tag_list,
        is_paused_upon_creation=False,
        render_template_as_native_obj=True,
        params={
            'reconcile_merge_tables': Param(
                False,
                type='boolean',
                title='Reconcile merge tables',
                description='Create/update staging, merge, and applicable history tables before views. '
                            'Does not reset ingestion progress or restore dropped data.',
            ),
        },
    )

    # Environment variables for the reconcile job
    env_vars = [
        k8s.V1EnvVar(name='DATASURFACE_PSP_NAME', value=psp_name),
        k8s.V1EnvVar(name='DATASURFACE_NAMESPACE', value=config['namespace_name']),
    ]
    env_vars.extend(build_safe_model_loader_env_vars(config))
    env_vars.extend(secret_manager.getCredential(
        config['merge_db_credential_secret_name'],
        config['merge_db_credential_secret_type']
    ))
    env_vars.extend(secret_manager.getCredential(
        config['git_credential_secret_name'],
        config['git_credential_secret_type']
    ))
    if config.get('git_ca_credential_secret_name') and config.get('git_ca_credential_secret_type'):
        env_vars.extend(secret_manager.getCredential(
            config['git_ca_credential_secret_name'],
            config['git_ca_credential_secret_type']
        ))
    # OpenTelemetry OTLP configuration
    env_vars.extend(build_otlp_env_vars(config))

    # Add DataContainer credential (needed to reconcile views on that container)
    if config.get('dc_credential_secret_name'):
        env_vars.extend(secret_manager.getCredential(
            config['dc_credential_secret_name'],
            config['dc_credential_secret_type']
        ))

    # Event publish credential (for Kafka event publishing)
    if config.get('event_publish_credential_secret_name'):
        env_vars.extend(secret_manager.getCredential(
            config['event_publish_credential_secret_name'],
            config['event_publish_credential_secret_type']
        ))
    if config.get('event_publish_ca_credential_secret_name'):
        env_vars.extend(secret_manager.getCredential(
            config['event_publish_ca_credential_secret_name'],
            config['event_publish_ca_credential_secret_type']
        ))

    # Git cache mounts
    _vols, _mounts = git_cache_mounts(config.get('git_cache_enabled'))

    # Render the complete argv as a native list so false adds no empty argument.
    # repr preserves each configured value as one argument, including spaces and quotes.
    base_reconcile_arguments = [
        '--psp', psp_name,
        '--data-container', data_container_name,
        '--git-repo-path', '/cache/git-cache',
        '--git-repo-type', config['git_repo_type'],
        '--git-repo-url', config['git_repo_url'],
        '--git-repo-owner', config['git_repo_owner'],
        '--git-repo-name', config['git_repo_repo_name'],
        '--git-repo-branch', config['git_repo_branch'],
        '--git-platform-repo-credential-name', config['git_credential_name'],
        '--rte-name', 'demo',
        '--max-cache-age-minutes', str(config.get('git_cache_max_age_minutes', 5))
    ] + (['--git-ca-certificate-credential-name', config['git_ca_credential_name']] if config.get('git_ca_credential_name') else []) \
      + (['--git-release-selector-hex', config['git_release_selector']] if config.get('git_release_selector') else []) \
      + (['--use-git-cache'] if config.get('git_cache_enabled') else ['--no-use-git-cache'])
    dc_reconcile_arguments = (
        '{{ ' + repr(base_reconcile_arguments)
        + " + (['--reconcile-merge-tables'] if params.reconcile_merge_tables else [])"
        + ' }}'
    )

    # DC reconcile job
    reconcile_job = build_pod_operator(
        task_id='dc_reconcile_job',
        execution_timeout=reconcile_execution_timeout,
        active_deadline_seconds=int(reconcile_execution_timeout.total_seconds()),
        # Pod name precomputed (RFC-1123-normalized) by the PSP config writer.
        name=config.get('pod_name') or f"{psp_name}-{data_container_name}-reconcile",
        namespace=config['namespace_name'],
        image=config['datasurface_docker_image'],
        cmds=['python', '-m', 'datasurface.entrypoints.reconcile_workspace_views'],
        arguments=dc_reconcile_arguments,
        env_vars=env_vars,
        image_pull_policy='IfNotPresent',
        # View reconciliation issues target DDL and therefore participates in
        # the same database-wide schema lock as ingestion/CQRS writers.  The
        # lease-only service account supplies the projected token and cluster
        # CA used to identify and renew that lock without granting broader API
        # access to the pod.
        service_account_name=LOCK_POD_SERVICE_ACCOUNT,
        automount_service_account_token=True,
        volumes=_vols,
        volume_mounts=_mounts,
        git_ca_secret_names=[config.get('git_ca_credential_secret_name')],
        resources=pod_resources_from_limits(
            config.get('job_limits', {}),
            {'requested_memory': '512Mi', 'requested_cpu': '200m', 'limits_memory': '2Gi', 'limits_cpu': '1000m'}
        ),
        dag=dag,
        workload_type='platform-control',
        priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
        weight_rule='absolute',
        do_xcom_push=False,
        safe_loader=True,
    )

    reconcile_gate_windows = config.get('maintenance_gate_windows')
    if reconcile_gate_windows:
        reconcile_maint_gate = ShortCircuitOperator(
            task_id='maintenance_window_gate',
            python_callable=lambda _windows=reconcile_gate_windows: not is_in_maintenance_window(
                datetime.now(timezone.utc), _windows
            ),
            dag=dag,
        )
        reconcile_maint_gate >> reconcile_job

    return dag

def create_cqrs_execution_dag(config: dict) -> DAG:
    """Create a CQRS execution DAG from configuration - runs CQRS sync job for a specific PSP/CRG/DataContainer"""
    psp_name = config['psp_name']
    crg_name = config['crg_name']
    data_container_name = config['data_container_name']
    schedule_string = config['schedule_string']
    worker_id = int(config.get('worker_id', 0))
    max_workers = int(config.get('max_workers', 1))
    if max_workers <= 0:
        raise ValueError(f"CQRS max_workers must be greater than 0, got {max_workers}")
    if worker_id < 0 or worker_id >= max_workers:
        raise ValueError(f"CQRS worker_id must be in [0, {max_workers}), got {worker_id}")
    
    # Create unique DAG ID
    dag_id = config.get('dag_id') or (
        f"{psp_name}_{crg_name}_{data_container_name}_cqrs"
        if max_workers <= 1
        else f"{psp_name}_{crg_name}_{data_container_name}_{worker_id}_cqrs"
    )
    
    # Default arguments for CQRS DAGs
    default_args = {
        'owner': 'datasurface',
        'depends_on_past': False,
        'start_date': datetime(2025, 1, 1),
        'email_on_failure': True,
        'email_on_retry': False,
        'retries': 1,  # Allow one retry for CQRS sync
        'retry_delay': timedelta(minutes=10),
    }
    
    # Create the DAG
    cqrs_schedule = build_airflow_schedule(
        schedule_string,
        config.get('schedule_crons'),
        config.get('schedule_timezone'),
    )
    dag = DAG(
        dag_id,
        default_args=default_args,
        description=f'CQRS sync DAG for {psp_name}/{crg_name}/{data_container_name} worker {worker_id + 1}/{max_workers}',
        schedule=cqrs_schedule,  # Run every X minutes - configurable per deployment needs
        catchup=False,
        max_active_runs=1,
        tags=['datasurface', 'cqrs_sync', psp_name, crg_name, f'{psp_name}.{crg_name}', data_container_name, f'worker-{worker_id}'],
        is_paused_upon_creation=False
    )
    
    # Environment variables for the CQRS job
    env_vars = [
        k8s.V1EnvVar(name='DATASURFACE_PSP_NAME', value=psp_name),
        k8s.V1EnvVar(name='DATASURFACE_NAMESPACE', value=config['namespace_name']),
    ]
    env_vars.extend(build_safe_model_loader_env_vars(config))
    env_vars.extend(secret_manager.getCredential(
        config['merge_db_credential_secret_name'],
        config['merge_db_credential_secret_type']
    ))
    env_vars.extend(secret_manager.getCredential(
        config['git_credential_secret_name'],
        config['git_credential_secret_type']
    ))
    if config.get('git_ca_credential_secret_name') and config.get('git_ca_credential_secret_type'):
        env_vars.extend(secret_manager.getCredential(
            config['git_ca_credential_secret_name'],
            config['git_ca_credential_secret_type']
        ))
    env_vars.extend(secret_manager.getCredential(
        config['cqrs_credential_secret_name'],
        config['cqrs_credential_secret_type']
    ))
    # OpenTelemetry OTLP configuration
    env_vars.extend(build_otlp_env_vars(config))

    # Event publish credential (for Kafka event publishing)
    if config.get('event_publish_credential_secret_name'):
        env_vars.extend(secret_manager.getCredential(
            config['event_publish_credential_secret_name'],
            config['event_publish_credential_secret_type']
        ))
    if config.get('event_publish_ca_credential_secret_name'):
        env_vars.extend(secret_manager.getCredential(
            config['event_publish_ca_credential_secret_name'],
            config['event_publish_ca_credential_secret_type']
        ))

    # Bulk object storage writer credential (for Parquet-on-S3 bulk staging
    # into the CRG data container). Only present when the CRG has a per-DC
    # BulkObjectStorageBinding configured for this data container. The PSP's
    # bulk credential is intentionally not injected here — the CRG container
    # may live in a different cloud or use a different writer principal.
    if config.get('bulk_object_storage_credential_secret_name'):
        env_vars.extend(secret_manager.getCredential(
            config['bulk_object_storage_credential_secret_name'],
            config['bulk_object_storage_credential_secret_type']
        ))
    if config.get('bulk_encryption_credential_secret_name'):
        env_vars.extend(secret_manager.getCredential(
            config['bulk_encryption_credential_secret_name'],
            config['bulk_encryption_credential_secret_type']
        ))

    # Git cache mounts
    _vols, _mounts = git_cache_mounts(config.get('git_cache_enabled'))
    # Pod name precomputed (RFC-1123-normalized, full worker-suffixed form) by the
    # PSP config writer; the f-string fallback covers rows written by an older image.
    cqrs_pod_name = config.get('pod_name')
    if not cqrs_pod_name:
        cqrs_pod_name = f"{psp_name}-{crg_name}-{data_container_name}-cqrs"
        if max_workers > 1:
            cqrs_pod_name = f"{cqrs_pod_name}-w{worker_id}"

    # CQRS sync job
    cqrs_job = build_pod_operator(
        task_id='cqrs_sync_job',
        name=cqrs_pod_name,
        namespace=config['namespace_name'],
        image=config['datasurface_docker_image'],
        cmds=['python', '-m', 'datasurface.entrypoints.jobs_cqrs'],
        arguments=[
            '--psp-name', psp_name,
            '--crg-name', crg_name,
            '--data-container-name', data_container_name,
            '--operation', 'cqrs-sync',
            '--git-repo-path', '/cache/git-cache',  # Use cache mount path
            '--git-repo-type', config['git_repo_type'],
            '--git-repo-url', config['git_repo_url'],
            '--git-repo-owner', config['git_repo_owner'],
            '--git-repo-name', config['git_repo_repo_name'],
            '--git-repo-branch', config['git_repo_branch'],
            '--git-platform-repo-credential-name', config['git_credential_name'],
            '--rte-name', 'demo',
            '--max-cache-age-minutes', str(config.get('git_cache_max_age_minutes', 5)),
            '--worker-id', str(worker_id),
            '--num-workers', str(max_workers)
        ] + (['--git-ca-certificate-credential-name', config['git_ca_credential_name']] if config.get('git_ca_credential_name') else []) \
          + (['--git-release-selector-hex', config['git_release_selector']] if config.get('git_release_selector') else []) \
          + (['--use-git-cache'] if config.get('git_cache_enabled') else ['--no-use-git-cache']),
        env_vars=env_vars,
        image_pull_policy='IfNotPresent',
        service_account_name=LOCK_POD_SERVICE_ACCOUNT,
        automount_service_account_token=True,
        volumes=_vols,
        volume_mounts=_mounts,
        git_ca_secret_names=[config.get('git_ca_credential_secret_name')],
        resources=pod_resources_from_limits(
            config.get('job_limits', {}),
            {'requested_memory': '512Mi', 'requested_cpu': '200m', 'limits_memory': '1Gi', 'limits_cpu': '1000m'}
        ),
        dag=dag,
        workload_type='cqrs',
        priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
        weight_rule='absolute',
        do_xcom_push=False,
        # CQRS keeps the default finite execution_timeout; the kubelet deadline backs it up.
        active_deadline_seconds=job_pod_active_deadline_seconds(JOB_EXECUTION_TIMEOUT, config),
    )

    cqrs_gate_windows = config.get('maintenance_gate_windows')
    if cqrs_gate_windows:
        if cqrs_schedule is None:
            # ExternallyTriggered CRG: the trigger service has already marked the event DISPATCHED,
            # and no schedule would run the sync later, so a skip would leave the replica stale
            # until the next event. Wait in reschedule mode until maintenance ends, as ingestion does.
            cqrs_maint_gate = PythonSensor(
                task_id='maintenance_window_gate',
                python_callable=lambda _windows=cqrs_gate_windows: not is_in_maintenance_window(
                    datetime.now(timezone.utc), _windows
                ),
                mode='reschedule',
                poke_interval=60,
                timeout=7 * 24 * 3600,
                dag=dag,
            )
        else:
            cqrs_maint_gate = ShortCircuitOperator(
                task_id='maintenance_window_gate',
                python_callable=lambda _windows=cqrs_gate_windows: not is_in_maintenance_window(
                    datetime.now(timezone.utc), _windows
                ),
                dag=dag,
            )
        cqrs_maint_gate >> cqrs_job

    return dag

@_with_dag_publication
def load_cqrs_configurations() -> dict:
    """Load CQRS configurations from database and create CQRS DAG objects"""
    generated_dags = {}
    
    try:
        import sqlalchemy
        from sqlalchemy import create_engine, text
        from sqlalchemy.engine import URL
        
        # Create database connection using helper
        engine = build_merge_engine_from_env_template(
            credential_secret_name='postgres-demo-merge',
            credential_secret_type='USER_PASSWORD',
            driver='postgresql+psycopg',
            host='ds-aws-pilot-test-postgres.ceziu2wcs0eo.us-east-1.rds.amazonaws.com',
            port=5432,
            database='merge_db',
            query_driver=''
        )
        if engine is None:
            expected_user, expected_pwd = get_merge_env_names_template('postgres-demo-merge')
            # Do NOT return {} here: an empty desired set makes sync_dag_lifecycle remove every
            # dynamic DAG (drop to 1). Raise instead so the enclosing handler re-raises and the
            # sync is skipped, preserving existing DAGs until creds reappear — same contract as a
            # transient read failure. Only a successful read of 0 active rows legitimately yields {}.
            raise RuntimeError(f"Missing Merge SQL credentials in environment variables: {expected_user}, {expected_pwd}")
        
        try:
            # Read from the PSP-specific CQRS table using template parameter
            # dag_id is now the primary key for direct lookup
            # Shard filter ensures each DAG file only loads its assigned DAGs
            cqrs_table_name = 'ds_ctl_demo_psp.cqrs_dags'
            rows = _publication_rows(engine, cqrs_table_name)
        finally:
            # Always dispose the engine to prevent connection pool leaks
            engine.dispose()

        # Map rows to DAGs using shared helper
        # dag_id is stored directly in the table, no need to reconstruct
        desired = map_rows_to_dags(
            rows,
            lambda r: (
                r[0],  # dag_id is the first column
                create_cqrs_execution_dag(json.loads(r[1]))
            )
        )
        generated_dags.update(desired)
        
    except Exception as e:
        # Re-raise (don't collapse to {}) so a transient read failure preserves existing DAGs
        # instead of removing them. See fetch_rows / load_platform_configurations.
        print(f"Error loading CQRS configurations: {e}")
        _logger.error(f"Error loading CQRS configurations: {e}")
        raise
    
    return generated_dags

@_with_dag_publication
def load_dc_reconcile_configurations() -> dict:
    """Load DC reconcile configurations from database and create DC reconcile DAG objects"""
    generated_dags = {}

    try:
        import sqlalchemy
        from sqlalchemy import create_engine, text
        from sqlalchemy.engine import URL

        # Create database connection using helper
        engine = build_merge_engine_from_env_template(
            credential_secret_name='postgres-demo-merge',
            credential_secret_type='USER_PASSWORD',
            driver='postgresql+psycopg',
            host='ds-aws-pilot-test-postgres.ceziu2wcs0eo.us-east-1.rds.amazonaws.com',
            port=5432,
            database='merge_db',
            query_driver=''
        )
        if engine is None:
            expected_user, expected_pwd = get_merge_env_names_template('postgres-demo-merge')
            # Do NOT return {} here: an empty desired set makes sync_dag_lifecycle remove every
            # dynamic DAG (drop to 1). Raise instead so the enclosing handler re-raises and the
            # sync is skipped, preserving existing DAGs until creds reappear — same contract as a
            # transient read failure. Only a successful read of 0 active rows legitimately yields {}.
            raise RuntimeError(f"Missing Merge SQL credentials in environment variables: {expected_user}, {expected_pwd}")

        try:
            # Read from the PSP-specific DC reconcile table
            # dag_id is now the primary key for direct lookup
            # Shard filter ensures each DAG file only loads its assigned DAGs
            dc_reconcile_table_name = 'ds_ctl_demo_psp.dc_reconcile_dags'
            rows = _publication_rows(engine, dc_reconcile_table_name)
        finally:
            # Always dispose the engine to prevent connection pool leaks
            engine.dispose()

        # Map rows to DAGs using shared helper
        # dag_id is stored directly in the table, no need to reconstruct
        desired = map_rows_to_dags(
            rows,
            lambda r: (
                r[0],  # dag_id is the first column
                create_dc_reconcile_dag(json.loads(r[1]))
            )
        )
        generated_dags.update(desired)

    except Exception as e:
        # Re-raise (don't collapse to {}) so a transient read failure preserves existing DAGs
        # instead of removing them. See fetch_rows / load_platform_configurations.
        print(f"Error loading DC reconcile configurations: {e}")
        _logger.error(f"Error loading DC reconcile configurations: {e}")
        raise

    return generated_dags

@_with_dag_publication
def sync_cqrs_dags(**context):
    """Synchronize dynamic CQRS DAGs with database configuration"""
    # Check if we're running during task execution (context provided) or module import (no context)
    is_task_execution = context.get('task_instance') is not None if context else False
    
    def log_message(msg):
        # Airflow 3.x: Use standard Python logging
        _logger.info(msg)
        print(msg)  # Also print for stdout capture
    
    try:
        log_message("=" * 80)
        log_message("🔄 CQRS DAG EXECUTION STARTED")
        log_message("=" * 80)
        
        # Step 1: Load current configuration from database
        log_message("📊 LOADING CQRS CONFIGURATIONS FROM DATABASE")
        log_message("=" * 60)
        
        current_dags = load_cqrs_configurations()
        log_message(f"📈 Found {len(current_dags)} CQRS DAG configurations in database")
        
        # Step 2: Compare with existing DAGs in globals
        existing_cqrs_dags = {k: v for k, v in globals().items()
                              if k.endswith('_cqrs') and hasattr(v, 'dag_id')}
        
        current_dag_ids = set(current_dags.keys())
        existing_dag_ids = set(existing_cqrs_dags.keys())
        
        to_create = current_dag_ids - existing_dag_ids
        to_remove = existing_dag_ids - current_dag_ids
        to_update = current_dag_ids & existing_dag_ids
        
        log_message(f"🆕 CQRS DAGs to CREATE: {len(to_create)}")
        log_message(f"🗑️  CQRS DAGs to REMOVE: {len(to_remove)}")
        log_message(f"🔄 CQRS DAGs to UPDATE: {len(to_update)}")
        
        # Step 3: Execute lifecycle changes via shared helper
        sync_dag_lifecycle(existing_cqrs_dags, current_dags, log_message)
        
        total_changes = len(to_remove) + len(to_create) + len(to_update)
        log_message(f"📊 TOTAL CQRS CHANGES: {total_changes}")
        log_message(f"📊 ACTIVE CQRS DAGS: {len(current_dags)}")
        
        summary = f"✅ CQRS Lifecycle complete: -{len(to_remove)} +{len(to_create)} ~{len(to_update)} = {len(current_dags)} active DAGs"
        return summary
        
    except Exception as e:
        error_msg = f"❌ CQRS DAG EXECUTION FAILED: {str(e)}"
        log_message(error_msg)
        if is_task_execution:
            raise Exception(f"❌ CQRS DAG failed: {str(e)}")
        else:
            return f"CQRS DAG creation failed: {str(e)}"


# The input-trigger evaluator pod runs every interval_minutes (its factory row; every minute by default) and only reads. A run holds the DAG's single run slot, so
# while an evaluation hangs no later one starts: this timeout frees the slot, losing at most 10 minutes of
# evaluations. It is generous because each run loads the model from git before it reads.
DT_INPUT_TRIGGER_EVALUATOR_TIMEOUT = timedelta(minutes=10)
# The evaluator row's interval_minutes (the PSP's dtInputTriggerIntervalMinutes). A row published before the
# setting existed has no key and runs every minute. Mirrors yellow_dp.dtInputTriggerIntervalProblem /
# dtInputTriggerCronSchedule (this file cannot import datasurface; test_dt_input_trigger_interval pins them).
DT_INPUT_TRIGGER_INTERVAL_CONFIG_KEY = 'interval_minutes'
DT_INPUT_TRIGGER_DEFAULT_INTERVAL_MINUTES = 1
DT_DAG_ACTIVE_RUN_STATES = ['queued', 'running']
# At most this many DataTransformer DAGs are started by one evaluator run. dispatch_datatransformer expands over
# select_dispatchable's list, and Airflow fails the task that pushes a list longer than [core] max_map_length
# (default 1024), so an uncapped list of more due DTs than that would start none of them, every minute. The rest
# are left for the next run. Keep this below the deployment's max_map_length.
DT_INPUT_TRIGGER_MAX_DISPATCH_PER_RUN = 512
# How many dispatch_datatransformer trigger tasks run at once, so a large dispatch does not take every pool slot.
DT_INPUT_TRIGGER_DISPATCH_PARALLELISM = 32
# How many deferred DAG ids the select task names in its log line; it always logs how many there are.
DT_INPUT_TRIGGER_DEFERRED_LOG_NAMES = 20


def dt_input_trigger_interval_minutes(trigger_config: Dict[str, Any]) -> int:
    """The evaluator row's run interval in minutes: an int from 1 to 60 that divides 60, or the default (every
    minute) when the row has none. Any other value is a malformed row and raises."""
    value = trigger_config.get(DT_INPUT_TRIGGER_INTERVAL_CONFIG_KEY)
    if value is None:
        return DT_INPUT_TRIGGER_DEFAULT_INTERVAL_MINUTES
    if type(value) is not int or value < 1 or value > 60 or 60 % value != 0:
        raise ValueError(f"DT input-trigger {DT_INPUT_TRIGGER_INTERVAL_CONFIG_KEY} must be an int from 1 to 60 that divides 60, "
                         + f"got {value!r}")
    return value


def dt_input_trigger_cron_schedule(interval_minutes: int) -> str:
    """The evaluator DAG's cron schedule: every minute, every N minutes, or hourly at minute 0."""
    if interval_minutes == 1:
        return '* * * * *'
    if interval_minutes == 60:
        return '0 * * * *'
    return f'*/{interval_minutes} * * * *'


def select_dispatchable_workspaces(platform_name: str, interval_minutes: int = DT_INPUT_TRIGGER_DEFAULT_INTERVAL_MINUTES,
                                   **context) -> list[str]:
    """Turn the evaluator's due workspaces into the DataTransformer DAG ids to trigger this minute.

    A DT DAG with a queued or running run is left alone: its run, or the evaluator next minute, picks the
    inputs up. A DT that failed recently is held until its end-based back-off elapses (Variable stamped by
    record_datatransformer_failure); evaluate already applied a start-based lower bound. The Variable is read even
    when the evaluator reports no failed attempts: a run that failed before its preload recorded an attempt (a pod
    that never started, a plan or peek failure) leaves no attempt record on an open batch, so it is held for the
    minimum back-off (one failed attempt) rather than redispatched the minute it ends.
    At most DT_INPUT_TRIGGER_MAX_DISPATCH_PER_RUN DAG ids are returned (cap_dispatch_for_run); the rest are logged
    and left for the next run. The evaluator's result is the only source of what is due, so a missing or malformed result
    fails this task (ruling 16) -- it is never read as "nothing is due".
    """
    ti = context['ti']
    payload = ti.xcom_pull(task_ids='evaluate_dt_input_triggers', key='return_value')
    if not isinstance(payload, dict):
        raise ValueError(
            f"evaluate_dt_input_triggers returned {type(payload).__name__}, not an object with due_workspaces")
    due = payload.get('due_workspaces')
    if not isinstance(due, list) or not all(isinstance(name, str) and name for name in due):
        raise ValueError(f"evaluate_dt_input_triggers returned malformed due_workspaces: {due!r}")
    failed = payload.get('failed_workspaces') or []
    if failed:
        _logger.warning(f"DT input-trigger evaluation failed for workspaces {failed}; they are not dispatched this minute")
    due_failed_attempts = payload.get('due_failed_attempts') or {}
    if not isinstance(due_failed_attempts, dict):
        due_failed_attempts = {}
    now = datetime.now(timezone.utc)
    dispatchable: list[str] = []
    for workspace_name in sorted(set(due)):
        dag_id = datatransformer_dag_id(platform_name, workspace_name)
        active = ti.get_dr_count(dag_id=dag_id, states=DT_DAG_ACTIVE_RUN_STATES)
        if active:
            _logger.info(f"{dag_id} has {active} active run(s); not dispatching it this minute")
            continue
        failed_attempts = due_failed_attempts.get(workspace_name, 0)
        if not isinstance(failed_attempts, int) or isinstance(failed_attempts, bool) or failed_attempts < 1:
            # No attempt record (the failure happened before preload wrote one): apply the minimum back-off.
            failed_attempts = 1
        ended_raw = None
        try:
            ended_raw = Variable.get(dt_attempt_ended_variable_key(dag_id), default=None)
        except Exception as read_err:
            _logger.warning(f"Could not read DT attempt end Variable for {dag_id}: {read_err}")
        if isinstance(ended_raw, str) and ended_raw:
            try:
                ended = datetime.fromisoformat(ended_raw)
                if ended.utcoffset() is None:
                    raise ValueError("naive")
                ended = ended.astimezone(timezone.utc)
                wait = timedelta(seconds=dt_trigger_retry_backoff_seconds(failed_attempts))
                if now - ended < wait:
                    _logger.info(
                        f"{dag_id} still in end-based back-off "
                        f"(failed_attempts={failed_attempts}, ended_at={ended.isoformat()}); "
                        f"not dispatching this minute")
                    continue
            except ValueError:
                _logger.warning(f"Ignoring malformed DT attempt end Variable for {dag_id}: {ended_raw!r}")
        dispatchable.append(dag_id)
    return cap_dispatch_for_run(dispatchable, context.get('dag_run'), interval_minutes)


def cap_dispatch_for_run(dispatchable: list[str], dag_run: Any,
                         interval_minutes: int = DT_INPUT_TRIGGER_DEFAULT_INTERVAL_MINUTES) -> list[str]:
    """Keep at most DT_INPUT_TRIGGER_MAX_DISPATCH_PER_RUN of the dispatchable DT DAG ids, so the mapped dispatch
    stays below Airflow's max_map_length; the others are logged and left for the next evaluator run.

    The evaluator does not report how long each DT has been due, so the kept window rotates instead: it starts at
    an offset that advances by the cap every evaluator run (the run's run_after in interval_minutes steps), over the
    name-sorted list. A DT dispatched this run has an active run at the next run and drops out of the list, so the
    deferred ones come next; the rotation also reaches a deferred DT when the dispatched ones finish before the next
    run and are due again. Counting runs rather than minutes keeps a longer interval from skipping windows.
    """
    cap = DT_INPUT_TRIGGER_MAX_DISPATCH_PER_RUN
    if len(dispatchable) <= cap:
        return dispatchable
    run_after = getattr(dag_run, 'run_after', None)
    run_index = int(run_after.timestamp() // (60 * interval_minutes)) if run_after is not None else 0
    start = (run_index * cap) % len(dispatchable)
    rotated = dispatchable[start:] + dispatchable[:start]
    selected, deferred = rotated[:cap], rotated[cap:]
    _logger.warning(
        f"{len(dispatchable)} DataTransformer DAGs are due and dispatchable; starting {len(selected)} this run "
        + f"(cap DT_INPUT_TRIGGER_MAX_DISPATCH_PER_RUN={cap}) and deferring {len(deferred)} to the next run. "
        + f"First deferred: {deferred[:DT_INPUT_TRIGGER_DEFERRED_LOG_NAMES]}")
    return selected


def check_failed_evaluations(platform_name: str, **context) -> None:
    """Fail the evaluator run visibly when it could not evaluate a DataTransformer.

    The evaluator lists a workspace whose evaluation raised (an unreachable CRG, a missing CRG credential,
    malformed batch state, a dialect SQL error) in failed_workspaces and still evaluates and dispatches the
    others, so a persistently failing DataTransformer would otherwise never run again while every run stays
    green. This is an isolated leaf after dispatch_datatransformer: it runs after the dispatch succeeded or was
    skipped because nothing was dispatchable, so it never holds back the healthy DataTransformers. A failed
    select or dispatch makes it upstream_failed, which fails the run itself.
    A missing or malformed report fails closed: the evaluation status is then unknown.

    Every run with a failing workspace fails this task. Alerting (and its de-duplication) is the job of the
    datasurface.dt_input_trigger.evaluation_failed_total metric and the shipped Prometheus rules.
    """
    ti = context['ti']
    payload = ti.xcom_pull(task_ids='evaluate_dt_input_triggers', key='return_value')
    failed = payload.get('failed_workspaces') if isinstance(payload, dict) else None
    if not isinstance(failed, list) or not all(isinstance(name, str) and name for name in failed):
        raise ValueError(
            "DT input-trigger evaluation status unknown: evaluate_dt_input_triggers returned no valid "
            + f"failed_workspaces list (got {payload!r}). See the evaluate_dt_input_triggers log.")
    current = sorted(set(failed))
    if not current:
        _logger.info("Every input-triggered DataTransformer was evaluated")
        return
    raise Exception(
        f"DT input-trigger evaluation failed for workspaces {current}; they were not dispatched. "
        + "The other DataTransformers were evaluated and dispatched. See the evaluate_dt_input_triggers log.")


def create_dt_input_trigger_dag(platform_config: PlatformConfig, trigger_config: Dict[str, Any]) -> DAG:
    """Create a platform's DataTransformer input-trigger evaluator DAG from its factory-table row.

    Every interval_minutes (the row's, else every minute): evaluate_dt_input_triggers (read-only pod) lists the platform's TriggerOnInputs
    DataTransformers whose inputs have committed new data; select_dispatchable drops those whose DAG
    already has a queued or running run; dispatch_datatransformer starts one run of each remaining DT
    DAG, marked triggered_by=input_evaluator so its preload task applies the input gate.
    """
    platform_name = platform_config['platform_name']
    dag_id = trigger_config['dag_id']
    if not dag_id.endswith(DAG_SUFFIX_DT_INPUT_TRIGGER):
        raise ValueError(f"DT input-trigger DAG id {dag_id!r} does not end with {DAG_SUFFIX_DT_INPUT_TRIGGER}")
    interval_minutes = dt_input_trigger_interval_minutes(trigger_config)

    # The PSP's freshness-check credentials (merge read + git model load + OTLP) plus each CRG
    # credential an input-triggered DT's placement needs to read its committed inputs.
    env_vars = list(freshness_check_env_vars)
    seen_credentials = set()
    for credential in trigger_config['crg_credentials']:
        if not isinstance(credential, dict) or not credential.get('name') or not credential.get('type'):
            raise ValueError(f"DT input-trigger CRG credential entry is malformed: {credential!r}")
        if credential['name'] in seen_credentials:
            continue
        seen_credentials.add(credential['name'])
        env_vars.extend(secret_manager.getCredential(credential['name'], credential['type']))
    env_vars = list({env.name: env for env in env_vars}.values())

    evaluator_args = [
        'evaluateDTInputTriggers',
        '--psp', "Demo_PSP",
        '--platform', platform_config['original_platform_name'],
        '--git-repo-path', "/cache/git-cache",
        '--git-repo-type', "github",
        '--git-repo-url', "https://github.com",
        '--git-repo-owner', "billynewport",
        '--git-repo-name', "demo_aws_model",
        '--git-repo-branch', "main",
        '--git-platform-repo-credential-name', "git",


        '--git-release-selector-hex', "7b2274797065223a202256657273696f6e5061747465726e52656c6561736553656c6563746f72222c202276657273696f6e5061747465726e223a2022765b302d395d2b5c5c2e5b302d395d2b5c5c2e5b302d395d2b2d64656d6f222c202272656c6561736554797065223a2022737461626c655f6f6e6c79227d",


        '--use-git-cache',

        '--rte-name', "demo",
        '--max-cache-age-minutes', "5",
    ]

    dag = DAG(
        dag_id,
        default_args={
            'owner': 'datasurface',
            'depends_on_past': False,
            'start_date': datetime(2025, 1, 1),
            'email_on_failure': True,
            'email_on_retry': False,
            # A failed evaluation is not retried: the next run evaluates afresh.
            'retries': 0,
        },
        description=f'DataTransformer input-trigger evaluator for {platform_name}',
        schedule=dt_input_trigger_cron_schedule(interval_minutes),
        catchup=False,
        max_active_runs=1,
        tags=['datasurface', 'datatransformer', 'dt_input_trigger', platform_name],
        is_paused_upon_creation=False,
    )

    # Read-only on git, exactly like the freshness pod: only the read-only compiled-model cache.
    volumes, volume_mounts = git_cache_mounts(
        True
    )
    evaluate = build_pod_operator(
        task_id='evaluate_dt_input_triggers',
        name=trigger_config['pod_name'],
        namespace='demo1-aws',
        image='registry.gitlab.com/datasurface-inc/datasurface/datasurface:v1.56.2',
        cmds=['python', '-m', 'datasurface.entrypoints.platform'],
        arguments=evaluator_args,
        env_vars=env_vars,
        image_pull_policy='IfNotPresent',
        volumes=volumes,
        volume_mounts=volume_mounts,
        git_ca_secret_names=[PLATFORM_GIT_CA_SECRET_NAME],
        resources=pod_resources_from_limits({}, {
            'requested_memory': '256Mi',
            'requested_cpu': '100m',
            'limits_memory': '1Gi',
            'limits_cpu': '1000m',
        }),
        dag=dag,
        workload_type='platform-control',
        priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
        weight_rule=SYSTEM_DAG_WEIGHT_RULE,
        do_xcom_push=True,
        execution_timeout=DT_INPUT_TRIGGER_EVALUATOR_TIMEOUT,
        active_deadline_seconds=int(DT_INPUT_TRIGGER_EVALUATOR_TIMEOUT.total_seconds()),
        safe_loader=True,
    )

    select = PythonOperator(
        task_id='select_dispatchable',
        python_callable=select_dispatchable_workspaces,
        op_kwargs={'platform_name': platform_name, 'interval_minutes': interval_minutes},
        priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
        weight_rule=SYSTEM_DAG_WEIGHT_RULE,
        dag=dag,
    )

    # One mapped trigger per DT DAG to start (at most DT_INPUT_TRIGGER_MAX_DISPATCH_PER_RUN, so the expansion stays
    # below max_map_length); none when nothing is dispatchable. The run id carries
    # this evaluation's UTC minute, so a repeated dispatch of the same minute is skipped, not failed.
    dispatch = TriggerDagRunOperator.partial(
        task_id='dispatch_datatransformer',
        conf={'triggered_by': DT_INPUT_EVALUATOR_TRIGGERED_BY},
        trigger_run_id="inputs__{{ dag_run.run_after.strftime('%Y%m%dT%H%M%S') }}",
        skip_when_already_exists=True,
        max_active_tis_per_dag=DT_INPUT_TRIGGER_DISPATCH_PARALLELISM,
        priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
        weight_rule=SYSTEM_DAG_WEIGHT_RULE,
        dag=dag,
    ).expand(trigger_dag_id=select.output)

    # none_failed: the leaf runs after the dispatch succeeded or was skipped (nothing dispatchable). It is the DAG's
    # only leaf, and a DagRun takes its final state from its leaves, so a failed select or dispatch must leave it
    # upstream_failed -- all_done would run it anyway and end the run green over a red task.
    check_failed = PythonOperator(
        task_id='check_failed_evaluations',
        python_callable=check_failed_evaluations,
        op_kwargs={'platform_name': platform_name},
        trigger_rule='none_failed',
        priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
        weight_rule=SYSTEM_DAG_WEIGHT_RULE,
        dag=dag,
    )

    evaluate >> select  # type: ignore
    dispatch >> check_failed  # type: ignore  # isolated leaf: a failed evaluation is visible, never blocks dispatch
    return dag


@_with_dag_publication
def create_factory_dags_from_database(silent: bool = False, **context):
    """Read factory DAG configurations from database and create factory DAGs in globals()
    
    Args:
        silent: If True, suppress verbose logging (used during task execution to avoid noise)
    """
    # Check if we're running during task execution (context provided) or module import (no context)
    is_task_execution = context.get('task_instance') is not None if context else False

    def log_message(msg):
        if silent:
            return  # Suppress logging during task execution mode
        # Airflow 3.x: Use standard Python logging
        _logger.info(msg)
        print(msg)  # Also print for stdout capture

    try:
        import sqlalchemy
        from sqlalchemy import create_engine, text
        from sqlalchemy.engine import URL

        merge_db_host = 'ds-aws-pilot-test-postgres.ceziu2wcs0eo.us-east-1.rds.amazonaws.com'
        merge_db_port = 5432
        merge_db_db_name = 'merge_db'
        merge_db_query = ''

        # Create database connection using helper function
        try:
            engine = build_merge_engine_from_env_template(
                credential_secret_name='postgres-demo-merge',
                credential_secret_type='USER_PASSWORD',
                driver='postgresql+psycopg',
                host=merge_db_host,
                port=merge_db_port,
                database=merge_db_db_name,
                query_driver=merge_db_query
            )
        except Exception as e:
            if is_task_execution:
                raise Exception(f"Failed to build Merge SQL engine: {e}")
            else:
                log_message(f"Merge SQL engine unavailable - factory DAGs will be created during task execution: {e}")
                return "Factory DAG creation deferred to task execution"

        if engine is None:
            expected_user, expected_pwd = get_merge_env_names_template('postgres-demo-merge')
            if is_task_execution:
                raise Exception(f"Missing Merge SQL credentials in environment variables: {expected_user}, {expected_pwd}")
            else:
                log_message(f"Missing Merge SQL credentials ({expected_user}, {expected_pwd}) - factory DAGs will be created during task execution")
                return "Factory DAG creation deferred to task execution"

        try:
            # Read factory DAG configurations - table created/populated by handleModelMerge
            # dag_id is now the primary key for direct lookup
            # Shard filter ensures each DAG file only loads its assigned factory DAGs
            factory_table_name = 'ds_ctl_demo_psp.factory_dags'
            configs = _publication_rows(engine, factory_table_name)
        finally:
            # Always dispose the engine to prevent connection pool leaks
            engine.dispose()

        # Build desired factory DAGs from configurations (per-row)
        # dag_id format: {platform}_factory_dag or {platform}_datatransformer_factory
        desired_factories = {}
        for dag_id, config_json in configs:
            config = json.loads(config_json)
            if dag_id.endswith('_factory_dag'):
                desired_factories[dag_id] = create_platform_factory_dag(config)
            elif dag_id.endswith('_datatransformer_factory'):
                desired_factories[dag_id] = create_datatransformer_factory_dag(config)

        # Each platform with an input-triggered DataTransformer has an evaluator row. Build it like the factory rows
        # above, without per-row isolation: a row that cannot be built (a malformed CRG credential entry, a bad
        # interval, an unreadable secret) raises, so discovery fails closed into Airflow's import-error channel and
        # the previously parsed evaluator keeps dispatching. Skipping the row would silently remove the platform's
        # only dispatcher for its input-triggered DataTransformers.
        for row_dag_id, row_config_json in configs:
            if _parse_dag_id(row_dag_id)['type'] != DAG_TYPE_DT_INPUT_TRIGGER:
                continue
            row_config = json.loads(row_config_json)
            evaluator_dag = create_dt_input_trigger_dag(row_config, row_config['dt_input_trigger'])
            if evaluator_dag.dag_id != row_dag_id:
                raise ValueError(f"evaluator row {row_dag_id} builds DAG {evaluator_dag.dag_id}")
            desired_factories[row_dag_id] = evaluator_dag

        # Also load CQRS DAGs from their table
        log_message("📊 LOADING CQRS CONFIGURATIONS")
        cqrs_dags = load_cqrs_configurations()
        desired_factories.update(cqrs_dags)
        log_message(f"📈 Added {len(cqrs_dags)} CQRS DAG configurations")

        # Also load DC reconcile DAGs from their table
        log_message("📊 LOADING DC RECONCILE CONFIGURATIONS")
        dc_reconcile_dags = load_dc_reconcile_configurations()
        desired_factories.update(dc_reconcile_dags)
        log_message(f"📈 Added {len(dc_reconcile_dags)} DC reconcile DAG configurations")

        # Find existing factory, CQRS, and DC reconcile DAGs created by this module
        existing_factories = {k: v for k, v in globals().items()
                              if (k.endswith('_factory_dag') or k.endswith('_datatransformer_factory') or
                                  k.endswith(DAG_SUFFIX_DT_INPUT_TRIGGER) or
                                  k.endswith('_cqrs') or k.endswith('_reconcile')) and hasattr(v, 'dag_id')}

        # Analyze lifecycle for summary
        existing_ids = set(existing_factories.keys())
        desired_ids = set(desired_factories.keys())
        to_create = desired_ids - existing_ids
        to_remove = existing_ids - desired_ids
        to_update = desired_ids & existing_ids

        # Apply lifecycle changes
        sync_dag_lifecycle(existing_factories, desired_factories, log_message)

        total_changes = len(to_remove) + len(to_create) + len(to_update)
        log_message(f"📊 TOTAL FACTORY, CQRS & DC RECONCILE CHANGES: {total_changes}")
        log_message(f"📊 ACTIVE FACTORY, CQRS & DC RECONCILE DAGS: {len(desired_factories)}")

        return f"Factory, CQRS & DC Reconcile DAG lifecycle: -{len(to_remove)} +{len(to_create)} ~{len(to_update)} = {len(desired_factories)} active"

    except Exception as e:
        error_msg = f"❌ Error creating factory & CQRS DAGs: {e}"
        log_message(error_msg)
        if is_task_execution:
            raise Exception(f"Factory & CQRS DAG creation failed: {str(e)}")
        else:
            # During scheduler discovery, re-raise so Airflow keeps the previously
            # parsed dynamic DAGs instead of treating a failed merge-DB read as
            # an empty desired set and deactivating everything.
            raise

# Create dynamic DAGs during module import
# Use parsing context to determine execution mode:
#   - dag_id is None → Discovery mode (scheduler parsing) → create ALL DAGs, verbose logging
#   - dag_id is set → Task execution → create ONLY the target DAG (optimization for Airflow 3.x)
#
# Airflow 3.x SDK task runner re-imports the Python file for every task execution.
# Without optimization, this would recreate ALL dynamic DAGs (potentially 1000+) for each task.
# The optimization parses the target dag_id and creates only that single DAG.
_parsing_context = get_parsing_context()
_target_dag_id = _parsing_context.dag_id
_is_discovery_mode = _target_dag_id is None
_silent_mode = not _is_discovery_mode  # Set module-level flag for all functions to use

if _is_discovery_mode:
    # Discovery mode: scheduler is parsing DAG files, create dynamic DAGs for this shard
    if _num_shards > 1:
        print(f"📦 Shard {_shard_number}/{_num_shards}: Loading DAGs where dag_hash % {_num_shards} = {_shard_number}")
    try:
        initial_factory_dags = create_factory_dags_from_database(silent=False)
        print(f"🚀 Factory & CQRS DAG creation during discovery: {initial_factory_dags}")
    except Exception as e:
        # Re-raise so the DAG-file parse FAILS on a transient merge-DB read error. Airflow retains
        # the previously-parsed DAGs rather than dropping to just the static factory DAG ("drop to 1").
        # The fetch_rows retry rides out brief blips; this preserves DAGs if the read ultimately fails.
        print(f"Warning: Failed to load initial Factory & CQRS DAGs during discovery: {e}")
        _logger.error(f"Failed to load initial Factory & CQRS DAGs during discovery: {e}")
        raise
else:
    # Task execution mode: SDK task runner is importing the file to run a specific task
    # OPTIMIZATION: Only create the single DAG needed instead of all dynamic DAGs
    try:
        _single_dag_result = _create_only_target_dag(_target_dag_id)
        if _single_dag_result is not None:
            # SUCCESS: Single DAG was created - log this prominently
            _logger.info(f"🎯 SINGLE-DAG OPTIMIZATION: {_single_dag_result}")
            print(f"🎯 SINGLE-DAG OPTIMIZATION: {_single_dag_result}")
        else:
            # Fallback: if single-DAG creation failed, create all DAGs silently
            _logger.info(f"⚠️ Single DAG creation returned None for {_target_dag_id}, falling back to full creation")
            print(f"⚠️ Single DAG creation returned None for {_target_dag_id}, falling back to full creation")
            create_factory_dags_from_database(silent=True)
    except Exception as e:
        # Silent fallback: try full creation if single-DAG creation fails
        _logger.info(f"⚠️ Single DAG creation failed for {_target_dag_id}: {e}, falling back to full creation")
        print(f"⚠️ Single DAG creation failed for {_target_dag_id}: {e}, falling back to full creation")
        try:
            create_factory_dags_from_database(silent=True)
        except Exception as e2:
            _logger.warning(f"Fallback full DAG creation also failed: {e2}")

# Factory & CQRS DAG Creation Task - Synchronize factory and CQRS DAGs from database configurations
# Airflow 3.x: provide_context removed - context always provided
factory_creation_task = PythonOperator(
    task_id='create_factory_and_cqrs_dags',
    python_callable=create_factory_dags_from_database,
    priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
    weight_rule=SYSTEM_DAG_WEIGHT_RULE,
    dag=dag
)

# End task
end_task = EmptyOperator(
    task_id='end_infrastructure_tasks',
    priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
    weight_rule=SYSTEM_DAG_WEIGHT_RULE,
    dag=dag
)

# Define task dependencies
# MERGE task runs first to generate infrastructure and populate factory DAG table
start_task >> merge_task  # type: ignore

# Factory creation runs after merge to read the populated factory DAG table
merge_task >> factory_creation_task  # type: ignore
merge_task >> process_commands_task  # type: ignore  # isolated leaf: runs on fresh model, its failure doesn't block the data plane

# INGESTION FRESHNESS Task - per-PSP freshness check (#12): emits datasurface.ingestion.freshness_*
# gauges for each of this PSP's DataPlatforms' stores-with-a-maxInterval. Isolated leaf: read-only,
# runs on a fresh model, and its failure never blocks the data plane. Needs merge (read batch_metrics)
# + git (load model) + OTLP (emit) creds; no CRG credentials.
_FRESHNESS_CHECK_ARGS = [
    'ingestionFreshnessCheck',
    '--psp', "Demo_PSP",
    '--git-repo-path', "/cache/git-cache",
    '--git-repo-type', "github",
    '--git-repo-url', "https://github.com",
    '--git-repo-owner', "billynewport",
    '--git-repo-name', "demo_aws_model",
    '--git-repo-branch', "main",
    '--git-platform-repo-credential-name', "git",


    '--git-release-selector-hex', "7b2274797065223a202256657273696f6e5061747465726e52656c6561736553656c6563746f72222c202276657273696f6e5061747465726e223a2022765b302d395d2b5c5c2e5b302d395d2b5c5c2e5b302d395d2b2d64656d6f222c202272656c6561736554797065223a2022737461626c655f6f6e6c79227d",


    '--use-git-cache',

    '--rte-name', "demo",
    '--max-cache-age-minutes', "5",
]
if _is_control_plane_owner:
    _freshness_volumes, _freshness_mounts = git_cache_mounts(
        True
    )
    _freshness_scratch_volumes, _freshness_scratch_mounts = safe_loader_scratch('freshness-check')
    _freshness_ca_volumes: list = []
    _freshness_ca_mounts: list = []
    _freshness_ca_env: list = []
    _freshness_ca_init: list = []
    _freshness_volumes = list(_freshness_volumes) + _freshness_scratch_volumes + _freshness_ca_volumes
    _freshness_mounts = list(_freshness_mounts) + _freshness_scratch_mounts + _freshness_ca_mounts
    freshness_check_task = KubernetesPodOperator(
        task_id='freshness_check_task',
        container_resources=k8s.V1ResourceRequirements(requests={'cpu': '500m'}),
        name='demo-psp-freshness-check',
        namespace='demo1-aws',
        image='registry.gitlab.com/datasurface-inc/datasurface/datasurface:v1.56.2',
        image_pull_secrets=DATASURFACE_IMAGE_PULL_SECRETS,
        security_context=DATASURFACE_POD_SECURITY_CONTEXT,
        container_security_context=DATASURFACE_SAFE_LOADER_CONTAINER_SECURITY_CONTEXT,
        cmds=['python', '-m', 'datasurface.entrypoints.platform'],
        arguments=_FRESHNESS_CHECK_ARGS,
        env_vars=_with_safe_loader_home(list(freshness_check_env_vars) + _freshness_ca_env),  # type: ignore  # merge (read batch_metrics) + git + OTLP
        labels=PLATFORM_CONTROL_POD_LABELS,
        automount_service_account_token=False,
        volumes=_freshness_volumes,
        volume_mounts=_freshness_mounts,
        init_containers=_freshness_ca_init or None,
        on_finish_action="delete_succeeded_pod",
        get_logs=True,
        startup_timeout_seconds=POD_STARTUP_TIMEOUT_SECONDS,
        priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
        weight_rule=SYSTEM_DAG_WEIGHT_RULE,
        dag=dag
    )
else:
    freshness_check_task = EmptyOperator(
        task_id='freshness_check_task',
        priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
        weight_rule=SYSTEM_DAG_WEIGHT_RULE,
        dag=dag,
    )
merge_task >> freshness_check_task  # type: ignore  # isolated leaf: read-only freshness gauges, never blocks the data plane


def check_eso_prune_status(**context):
    """Fail visibly when the post-publish ExternalSecret prune failed.

    The model-merge base container runs prune only after publication committed, then reports
    {"eso_prune_exit_code": <int>} through the KPO XCom sidecar instead of failing the merge
    task. This task is an isolated leaf, so a prune failure fails the DAG run without marking
    the factory, command, freshness, security, metrics or table-removal tasks upstream_failed.
    A missing or malformed report fails closed: prune status is then unknown.
    """
    payload = context['ti'].xcom_pull(task_ids='infrastructure_merge_task', key='return_value')
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            payload = None
    exit_code = payload.get('eso_prune_exit_code') if isinstance(payload, dict) else None
    if not isinstance(exit_code, int) or isinstance(exit_code, bool):
        raise Exception(
            "ExternalSecret prune status unknown: infrastructure_merge_task pushed no "
            + f"eso_prune_exit_code XCom (got {payload!r}). See the merge task's base-container log."
        )
    if exit_code != 0:
        raise Exception(
            f"ExternalSecret prune failed with exit code {exit_code} after the model publish "
            + "committed. Downstream infrastructure tasks were not blocked; obsolete ExternalSecrets "
            + "are not being retired until this is fixed. See infrastructure_merge_task's log."
        )
    _logger.info("ExternalSecret prune completed after model publish")


if _is_control_plane_owner:
    eso_prune_status_task = PythonOperator(
        task_id='eso_prune_status_task',
        python_callable=check_eso_prune_status,
        priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
        weight_rule=SYSTEM_DAG_WEIGHT_RULE,
        dag=dag,
    )
else:
    eso_prune_status_task = EmptyOperator(
        task_id='eso_prune_status_task',
        priority_weight=SYSTEM_DAG_PRIORITY_WEIGHT,
        weight_rule=SYSTEM_DAG_WEIGHT_RULE,
        dag=dag,
    )
merge_task >> eso_prune_status_task  # type: ignore  # isolated leaf: prune failure is visible, never blocks the data plane

# Security and metrics can run in parallel after factory creation
# Reconcile views are now handled by dedicated DC reconcile DAGs
factory_creation_task >> [apply_security_task, metrics_collector_task]  # type: ignore

# Table removal runs after security is applied
apply_security_task >> table_removal_task  # type: ignore

# All tasks complete before end
[metrics_collector_task, table_removal_task] >> end_task  # type: ignore