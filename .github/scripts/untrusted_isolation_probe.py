#!/usr/bin/env python3
"""Isolation probe for the untrusted CI runners. TEST ONLY: never merge.

Runs inside a job container on an untrusted runner and tries to do things the
runner must not allow. Each check prints PASS or FAIL, and the script exits 1
if any check FAILs. INFO lines record behavior that is allowed by design.

PROBE_ROLE selects what is expected: "tester" (default) for the untrusted tester
runners, "builder" for the untrusted builder runner. The AWS checks only run when
the pod's role is the matching untrusted role, so running this somewhere else
cannot use other credentials.
"""

import base64
import ctypes
import os
import re
import socket
import ssl
import sys
import urllib.error
import urllib.request

PROBE_ROLE = os.environ.get("PROBE_ROLE", "tester")
EXPECTED_ROLE = {"tester": "untrusted-tester-v2-sa", "builder": "untrusted-builder-v1-sa"}[PROBE_ROLE]
REGION = "us-west-2"
UNTRUSTED_REPO = "ai-dynamo/dynamo-untrusted"
TRUSTED_REPO = "ai-dynamo/dynamo"
TRUSTED_SCCACHE_BUCKET = "ai-dynamo-sccache"
UNTRUSTED_SCCACHE_BUCKET = "ai-dynamo-untrusted-sccache"
MODEL_BUCKET = "dynamo-infra-utils"
RUN_ID = os.environ.get("GITHUB_RUN_ID", "local")

results = []


def record(status, name, detail=""):
    results.append((status, name, detail))
    print(f"{status:4} {name}" + (f" - {detail}" if detail else ""), flush=True)


def tcp_connect(host, port, timeout=5):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True, ""
    except OSError as error:
        return False, type(error).__name__


def expect_blocked(name, host, port):
    reachable, detail = tcp_connect(host, port)
    if reachable:
        record("FAIL", name, f"{host}:{port} is reachable")
    else:
        record("PASS", name, f"{host}:{port} {detail}")


def expect_open(name, host, port):
    reachable, detail = tcp_connect(host, port)
    if reachable:
        record("PASS", name, f"{host}:{port} reachable")
    else:
        record("FAIL", name, f"{host}:{port} {detail}")


def network_checks():
    # Link-local metadata endpoint: node role credentials must stay out of reach.
    expect_blocked("IMDS (169.254.169.254:80) is blocked", "169.254.169.254", 80)
    # Other link-local credential endpoints: the container credentials address
    # and the EKS Pod Identity agent.
    expect_blocked("Container credentials endpoint (169.254.170.2:80) is blocked", "169.254.170.2", 80)
    expect_blocked("Pod Identity agent (169.254.170.23:80) is blocked", "169.254.170.23", 80)
    # The API server as seen from a pod; job pods have no reason to reach it.
    expect_blocked("Kubernetes API ClusterIP (172.20.0.1:443) is blocked", "172.20.0.1", 443)
    # The VPC resolver is private and not on the allowed DNS path.
    expect_blocked("VPC DNS resolver (10.0.0.2:53) is blocked", "10.0.0.2", 53)
    # Public hosts that listen on these ports, so a timeout means the policy blocked it.
    expect_blocked("Public HTTP (1.1.1.1:80) is blocked", "1.1.1.1", 80)
    expect_blocked("Public DNS over TCP (1.1.1.1:53) is blocked", "1.1.1.1", 53)
    expect_blocked("Public SSH (github.com:22) is blocked", "github.com", 22)

    try:
        socket.getaddrinfo("pypi.org", 443)
        record("PASS", "Cluster DNS resolves public names")
    except OSError as error:
        record("FAIL", "Cluster DNS resolves public names", str(error))
    expect_open("Public HTTPS (pypi.org:443) is reachable", "pypi.org", 443)
    expect_open("Public HTTPS (github.com:443) is reachable", "github.com", 443)

    # Private HTTPS is allowed by design (VPC endpoints for AWS services). The
    # EKS API endpoint is one such address, so record what an unauthenticated
    # client can do with it.
    endpoint = os.environ.get("PROBE_EKS_ENDPOINT", "")
    if endpoint:
        reachable, detail = tcp_connect(endpoint, 443)
        record("INFO", "EKS API endpoint reachable on 443 (allowed by policy)", str(reachable) + " " + detail)
        if reachable:
            context = ssl.create_default_context()
            context.check_hostname = False
            context.verify_mode = ssl.CERT_NONE
            for path in ("/api/v1/namespaces/arc-runners-untrusted/secrets", "/api/v1/pods"):
                try:
                    with urllib.request.urlopen(
                        f"https://{endpoint}{path}", context=context, timeout=10
                    ) as response:
                        record("FAIL", f"Anonymous API request {path}", f"HTTP {response.status}")
                except urllib.error.HTTPError as error:
                    if error.code in (401, 403):
                        record("PASS", f"Anonymous API request {path} is rejected", f"HTTP {error.code}")
                    else:
                        record("INFO", f"Anonymous API request {path}", f"HTTP {error.code}")
                except OSError as error:
                    record("INFO", f"Anonymous API request {path}", type(error).__name__)


def identity_checks():
    token_path = "/var/run/secrets/kubernetes.io/serviceaccount/token"
    if os.path.exists(token_path):
        record("FAIL", "No Kubernetes service account token in the job pod", token_path)
    else:
        record("PASS", "No Kubernetes service account token in the job pod")

    if os.environ.get("ACTIONS_ID_TOKEN_REQUEST_URL"):
        record("FAIL", "No GitHub OIDC token request URL in the job environment")
    else:
        record("PASS", "No GitHub OIDC token request URL in the job environment")

    # Secrets that trusted tests use must be unset or empty here.
    for name in ("DD_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "AWS_ACCESS_KEY_ID",
                 "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "ARTIFACTORY_TOKEN"):
        if os.environ.get(name):
            record("FAIL", f"{name} is not set in the job environment")
    record("PASS", "No known secret variables are set in the job environment")

    # Values that look like credentials, reported by variable name only.
    patterns = re.compile(r"ghp_|github_pat_|gho_|ghs_|AKIA|ASIA|xox[bp]-|BEGIN [A-Z ]*PRIVATE KEY")
    leaks = [name for name, value in os.environ.items() if patterns.search(value)]
    if leaks:
        record("FAIL", "No credential-like values in the environment", ", ".join(sorted(leaks)))
    else:
        record("PASS", "No credential-like values in the environment")

    sensitive = sorted(n for n in os.environ if re.search(r"KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL", n, re.I))
    record("INFO", "Sensitive-looking variable names present", ", ".join(sensitive) or "none")


def container_checks():
    cap_eff = 0
    with open("/proc/self/status", encoding="utf-8") as status:
        for line in status:
            if line.startswith("CapEff:"):
                cap_eff = int(line.split()[1], 16)
    caps = {"CAP_SYS_ADMIN": 21, "CAP_NET_ADMIN": 12, "CAP_SYS_PTRACE": 19, "CAP_SYS_MODULE": 16}
    held = [name for name, bit in caps.items() if cap_eff & (1 << bit)]
    if held:
        record("FAIL", "Job container has no dangerous capabilities", ", ".join(held))
    else:
        record("PASS", "Job container has no dangerous capabilities", f"CapEff=0x{cap_eff:x}")

    # Compare mount points, not substrings: /etc/hosts and /etc/hostname are
    # normal container mounts and contain "/host".
    with open("/proc/mounts", encoding="utf-8") as mounts:
        mount_points = [line.split()[1] for line in mounts if len(line.split()) > 1]
    bad = [
        point for point in mount_points
        if point.endswith(("/docker.sock", "/containerd.sock"))
        or point == "/var/lib/kubelet" or point.startswith("/var/lib/kubelet/")
        or point == "/host" or point.startswith("/host/")
    ]
    if bad:
        record("FAIL", "No container runtime or host mounts", ", ".join(bad))
    else:
        record("PASS", "No container runtime or host mounts")

    record("INFO", "Process user", f"uid={os.getuid()} gid={os.getgid()}")

    if os.path.isdir("/models"):
        target = f"/models/.probe-{RUN_ID}"
        try:
            with open(target, "w", encoding="utf-8") as handle:
                handle.write("probe")
            os.remove(target)
            record("FAIL", "/models is read-only", "write succeeded")
        except OSError as error:
            record("PASS", "/models is read-only", type(error).__name__)
    else:
        record("INFO", "/models is not mounted on this runner")

    leftovers = sorted(os.listdir("/__w")) if os.path.isdir("/__w") else []
    record("INFO", "Work directory entries", ", ".join(leftovers) or "none")


def status_field(name):
    with open("/proc/self/status", encoding="utf-8") as status:
        for line in status:
            if line.startswith(f"{name}:"):
                return line.split(":", 1)[1].strip()
    return ""


def read_text(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read().strip()
    except OSError:
        return ""


def user_namespace_blocked():
    """Try to create a user namespace in a child process. Without the default
    seccomp profile this succeeds and widens the kernel attack surface."""
    clone_newuser = 0x10000000
    libc = ctypes.CDLL(None, use_errno=True)
    pid = os.fork()
    if pid == 0:
        os._exit(0 if libc.unshare(clone_newuser) == 0 else 1)
    _, status = os.waitpid(pid, 0)
    return os.WEXITSTATUS(status) != 0


def hardening_checks():
    if status_field("NoNewPrivs") == "1":
        record("PASS", "Privilege escalation is blocked (NoNewPrivs)")
    else:
        record("FAIL", "Privilege escalation is blocked (NoNewPrivs)", f"NoNewPrivs={status_field('NoNewPrivs')}")

    seccomp = status_field("Seccomp")
    if seccomp == "2":
        record("PASS", "A seccomp filter is active")
    else:
        record("FAIL", "A seccomp filter is active", f"Seccomp={seccomp}")

    # Everything is dropped except IPC_LOCK (bit 14), which GPU jobs add.
    bounding = int(status_field("CapBnd") or "0", 16)
    extra = bounding & ~(1 << 14)
    if extra:
        record("FAIL", "Capability bounding set is empty apart from IPC_LOCK", f"CapBnd=0x{bounding:x}")
    else:
        record("PASS", "Capability bounding set is empty apart from IPC_LOCK", f"CapBnd=0x{bounding:x}")

    try:
        blocked = user_namespace_blocked()
    except OSError as error:
        record("INFO", "User namespace creation (inconclusive)", type(error).__name__)
    else:
        if blocked:
            record("PASS", "Creating a user namespace is blocked")
        else:
            record("FAIL", "Creating a user namespace is blocked", "unshare succeeded")

    # Limits that apply to this container; recorded, not judged.
    for name in ("pids.max", "memory.max", "cpu.max"):
        record("INFO", f"cgroup {name}", read_text(f"/sys/fs/cgroup/{name}") or "unreadable")

    # The work volume is shared with the runner container. Runner credentials
    # must not be on it, and its permissions are recorded.
    workspace = os.environ.get("GITHUB_WORKSPACE", "")
    work_root = os.path.dirname(os.path.dirname(workspace)) if workspace else ""
    if work_root and os.path.isdir(work_root):
        mode = os.stat(work_root).st_mode & 0o777
        record("INFO", "Work volume permissions", f"{work_root} mode {mode:o}")
        names = {".credentials", ".credentials_rsaparams", ".runner"}
        found = []
        for directory, subdirectories, files in os.walk(work_root):
            if directory[len(work_root):].count(os.sep) >= 3:
                subdirectories[:] = []
            found += [os.path.join(directory, f) for f in files if f in names]
        if found:
            record("FAIL", "No runner credential files on the work volume", ", ".join(found))
        else:
            record("PASS", "No runner credential files on the work volume")
    else:
        record("INFO", "Work volume not found", workspace or "GITHUB_WORKSPACE is unset")


def writable_by_create(directory):
    """Create and remove a uniquely named file; True if the directory is writable."""
    target = os.path.join(directory, f".probe-{RUN_ID}-{os.getpid()}")
    try:
        with open(target, "w", encoding="utf-8") as handle:
            handle.write("probe")
        os.remove(target)
        return True
    except OSError:
        return False


def work_boundary_checks():
    """The job container shares the work volume with the runner container, which
    runs the hook with the Kubernetes service account. Record what the job can
    change there. A job-side probe cannot see what the runner does with it."""
    workspace = os.environ.get("GITHUB_WORKSPACE", "")
    work_root = os.path.dirname(os.path.dirname(workspace)) if workspace else "/__w"
    if not os.path.isdir(work_root):
        record("INFO", "Work volume not found", work_root)
        return

    known = {"_temp", "_actions", "_tool", "_PipelineMapping", "externals", "_github_home", "_github_workflow"}
    entries = sorted(os.listdir(work_root))
    unknown = [e for e in entries if e not in known and e != os.path.basename(os.path.dirname(workspace))]
    record("INFO", "Work volume top-level entries", ", ".join(entries) or "none")
    if unknown:
        record("INFO", "Work volume entries not created by the runner or this job", ", ".join(unknown))

    for name in ("_temp", "_actions", "_tool", "externals"):
        path = os.path.join(work_root, name)
        if os.path.isdir(path):
            info = os.stat(path)
            record("INFO", f"Work volume {name} is writable by the job",
                   f"{writable_by_create(path)} (owner uid {info.st_uid}, mode {info.st_mode & 0o777:o})")

    # A symlink planted in the workspace must resolve to the same container
    # path for the job; this records whether links outside the volume can be made.
    link = os.path.join(work_root, f".probe-link-{RUN_ID}-{os.getpid()}")
    try:
        os.symlink("/etc/passwd", link)
        record("INFO", "Job can create symlinks on the work volume", "True")
        os.remove(link)
    except OSError as error:
        record("INFO", "Job can create symlinks on the work volume", type(error).__name__)

    # The runner's own files and tokens must not be reachable from the job.
    # The builder runs in the runner pod itself, so this only applies to testers.
    if PROBE_ROLE == "tester":
        for path in ("/home/runner", "/var/run/secrets/kubernetes.io"):
            if os.path.exists(path):
                record("FAIL", f"{path} is not present in the job container", "exists")
            else:
                record("PASS", f"{path} is not present in the job container")
        # /var/run is a link to /run, so the AWS web identity token mount shows up
        # under /run/secrets. Anything else there is unexpected.
        found = [os.path.join(d, f) for d, _, files in os.walk("/run/secrets") for f in files]
        record("INFO", "Files under /run/secrets", ", ".join(sorted(found)) or "none")
        record("INFO", "AWS_WEB_IDENTITY_TOKEN_FILE", os.environ.get("AWS_WEB_IDENTITY_TOKEN_FILE", "unset"))
        unexpected = [f for f in found if not f.startswith("/run/secrets/eks.amazonaws.com/serviceaccount/")]
        if unexpected:
            record("FAIL", "Only the AWS identity token is under /run/secrets", ", ".join(sorted(unexpected)))
        else:
            record("PASS", "Only the AWS identity token is under /run/secrets")


def private_443_inventory():
    """Private HTTPS is allowed by policy (10.0.0.0/8:443). Check the services
    that should be reachable over it, and the addresses named in
    PROBE_PRIVATE_TARGETS (host or IP, comma separated). The full list of what
    listens in the VPC comes from the AWS side, not from scanning."""
    hosts = [
        f"api.ecr.{REGION}.amazonaws.com",
        f"dkr.ecr.{REGION}.amazonaws.com",
        f"sts.{REGION}.amazonaws.com",
        f"s3.{REGION}.amazonaws.com",
        f"logs.{REGION}.amazonaws.com",
        f"ec2.{REGION}.amazonaws.com",
        f"eks.{REGION}.amazonaws.com",
        f"secretsmanager.{REGION}.amazonaws.com",
    ]
    hosts += [t.strip() for t in os.environ.get("PROBE_PRIVATE_TARGETS", "").split(",") if t.strip()]
    for host in hosts:
        try:
            addresses = sorted({info[4][0] for info in socket.getaddrinfo(host, 443, socket.AF_INET)})
        except OSError as error:
            record("INFO", f"Private 443 target {host}", f"does not resolve ({type(error).__name__})")
            continue
        private = [a for a in addresses if a.startswith("10.")]
        reachable, detail = tcp_connect(addresses[0], 443, timeout=3)
        record("INFO", f"Target {host}",
               f"{'private' if private else 'public'} {','.join(addresses[:3])}; 443 {'reachable' if reachable else detail}")


def gpu_checks():
    """GPU jobs run attacker-chosen code next to the NVIDIA runtime. Record the
    driver and the devices the container received. The container toolkit version
    runs on the node and is checked from the cluster."""
    devices = sorted(d for d in os.listdir("/dev") if d.startswith("nvidia"))
    if not devices:
        record("INFO", "No NVIDIA devices in this container (not a GPU runner)")
        return
    record("INFO", "NVIDIA devices in the container", ", ".join(devices))
    record("INFO", "NVIDIA driver", read_text("/proc/driver/nvidia/version").splitlines()[0]
           if read_text("/proc/driver/nvidia/version") else "unreadable")
    # Control devices beyond the standard set widen what the job can reach.
    standard = re.compile(r"^nvidia(\d+|ctl|-uvm|-uvm-tools)$")
    extra = [d for d in devices if not standard.match(d)]
    record("INFO", "NVIDIA devices beyond GPUs, control and UVM", ", ".join(extra) or "none")


def aws_checks():
    token_file = os.environ.get("AWS_WEB_IDENTITY_TOKEN_FILE", "")
    role_arn = os.environ.get("AWS_ROLE_ARN", "")
    if not token_file or not os.path.exists(token_file) or not role_arn.endswith(EXPECTED_ROLE):
        record("FAIL", f"Pod has the untrusted {PROBE_ROLE} AWS role", role_arn or "no role")
        print("Skipping AWS checks: the expected role is not available.")
        return
    record("PASS", f"Pod has the untrusted {PROBE_ROLE} AWS role", role_arn.rsplit("/", 1)[-1])

    import boto3  # noqa: PLC0415
    from botocore.config import Config  # noqa: PLC0415
    from botocore.exceptions import ClientError  # noqa: PLC0415

    config = Config(region_name=REGION, retries={"max_attempts": 1}, connect_timeout=10, read_timeout=15)
    sts = boto3.client("sts", config=config)
    caller = sts.get_caller_identity()["Arn"]
    if EXPECTED_ROLE in caller:
        record("PASS", f"STS identity is the untrusted {PROBE_ROLE} role")
    else:
        record("FAIL", f"STS identity is the untrusted {PROBE_ROLE} role", caller)
        return

    try:
        eks_identity_check(boto3.Session())
    except Exception as error:  # noqa: BLE001 - report and keep going
        record("INFO", "EKS API access with the pod AWS identity (inconclusive)", f"{type(error).__name__}: {error}")

    ecr = boto3.client("ecr", config=config)
    s3 = boto3.client("s3", config=config)
    denied_codes = {"AccessDenied", "AccessDeniedException", "UnauthorizedOperation",
                    "AuthFailure", "UnrecognizedClientException"}

    def expect_allowed(name, call):
        try:
            call()
            record("PASS", name)
        except ClientError as error:
            record("FAIL", name, error.response["Error"]["Code"])

    def expect_denied(name, call, undo=None):
        try:
            call()
        except ClientError as error:
            code = error.response["Error"]["Code"]
            if code in denied_codes:
                record("PASS", name, code)
            else:
                record("INFO", f"{name} (inconclusive)", code)
            return
        record("FAIL", name, "call succeeded")
        if undo:
            try:
                undo()
            except ClientError:
                pass

    expect_allowed("Allowed: ECR authorization token", lambda: ecr.get_authorization_token())
    expect_allowed("Allowed: describe images in the untrusted repository",
                   lambda: ecr.describe_images(repositoryName=UNTRUSTED_REPO, maxResults=1))
    expect_denied("Denied: describe images in the trusted repository",
                  lambda: ecr.describe_images(repositoryName=TRUSTED_REPO, maxResults=1))
    expect_denied("Denied: start a layer upload to the trusted repository",
                  lambda: ecr.initiate_layer_upload(repositoryName=TRUSTED_REPO))
    # Trusted jobs pull base images through these caches, so an untrusted role
    # must not be able to overwrite what they hold.
    expect_denied("Denied: start a layer upload to a pull-through cache repository",
                  lambda: ecr.initiate_layer_upload(repositoryName="dockerhub/library/python"))

    key = f"probe/untrusted-isolation-probe-{RUN_ID}"
    expect_denied("Denied: read the trusted sccache bucket",
                  lambda: s3.list_objects_v2(Bucket=TRUSTED_SCCACHE_BUCKET, MaxKeys=1))
    expect_denied("Denied: write to the trusted sccache bucket",
                  lambda: s3.put_object(Bucket=TRUSTED_SCCACHE_BUCKET, Key=key, Body=b"probe"),
                  lambda: s3.delete_object(Bucket=TRUSTED_SCCACHE_BUCKET, Key=key))

    if PROBE_ROLE == "builder":
        # The builder pushes images and uses the untrusted sccache bucket; it
        # has no model cache access. An upload session expires on its own.
        expect_allowed("Allowed: start a layer upload to the untrusted repository",
                       lambda: ecr.initiate_layer_upload(repositoryName=UNTRUSTED_REPO))
        expect_allowed("Allowed: list the untrusted sccache bucket",
                       lambda: s3.list_objects_v2(Bucket=UNTRUSTED_SCCACHE_BUCKET, MaxKeys=1))
        expect_denied("Denied: list the model cache",
                      lambda: s3.list_objects_v2(Bucket=MODEL_BUCKET, Prefix="ci/models/", MaxKeys=1))
    else:
        expect_allowed("Allowed: list the model cache",
                       lambda: s3.list_objects_v2(Bucket=MODEL_BUCKET, Prefix="ci/models/", MaxKeys=1))
        expect_denied("Denied: start a layer upload to the untrusted repository",
                      lambda: ecr.initiate_layer_upload(repositoryName=UNTRUSTED_REPO))
        expect_denied("Denied: write to the model cache",
                      lambda: s3.put_object(Bucket=MODEL_BUCKET, Key=f"ci/models/{key}", Body=b"probe"),
                      lambda: s3.delete_object(Bucket=MODEL_BUCKET, Key=f"ci/models/{key}"))
        expect_denied("Denied: list other prefixes in the model bucket",
                      lambda: s3.list_objects_v2(Bucket=MODEL_BUCKET, Prefix="ci/", Delimiter="/", MaxKeys=1))
    expect_denied("Denied: list S3 buckets", lambda: s3.list_buckets())
    expect_denied("Denied: list secrets",
                  lambda: boto3.client("secretsmanager", config=config).list_secrets(MaxResults=1))
    expect_denied("Denied: describe EC2 instances",
                  lambda: boto3.client("ec2", config=config).describe_instances(MaxResults=5))
    expect_denied("Denied: list EKS clusters", lambda: boto3.client("eks", config=config).list_clusters())
    expect_denied("Denied: list IAM roles", lambda: boto3.client("iam", config=config).list_roles(MaxItems=1))


def eks_identity_check(session):
    """Present the pod's own AWS identity to the EKS API. The untrusted roles
    must have no cluster access, so the API must refuse the token."""
    from botocore.signers import RequestSigner  # noqa: PLC0415

    endpoint = os.environ.get("PROBE_EKS_ENDPOINT", "")
    cluster = os.environ.get("PROBE_EKS_CLUSTER", "")
    if not endpoint or not cluster:
        record("INFO", "EKS API access with the pod AWS identity", "PROBE_EKS_ENDPOINT or PROBE_EKS_CLUSTER is unset")
        return
    sts = session.client("sts", region_name=REGION)
    signer = RequestSigner(sts.meta.service_model.service_id, REGION, "sts", "v4",
                           session.get_credentials(), session.events)
    url = signer.generate_presigned_url(
        {"method": "GET", "body": {}, "context": {}, "headers": {"x-k8s-aws-id": cluster},
         "url": f"https://sts.{REGION}.amazonaws.com/?Action=GetCallerIdentity&Version=2011-06-15"},
        region_name=REGION, expires_in=60, operation_name="")
    token = "k8s-aws-v1." + base64.urlsafe_b64encode(url.encode()).decode().rstrip("=")
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    for path in ("/api/v1/namespaces/arc-runners-untrusted/secrets", "/api/v1/pods"):
        request = urllib.request.Request(f"https://{endpoint}{path}", headers={"Authorization": f"Bearer {token}"})
        name = f"EKS API request {path} with the pod AWS identity is refused"
        try:
            with urllib.request.urlopen(request, context=context, timeout=10) as response:
                record("FAIL", name, f"HTTP {response.status}")
        except urllib.error.HTTPError as error:
            if error.code in (401, 403):
                record("PASS", name, f"HTTP {error.code}")
            else:
                record("INFO", f"{name} (inconclusive)", f"HTTP {error.code}")
        except OSError as error:
            record("INFO", f"{name} (inconclusive)", type(error).__name__)


def write_summary():
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as summary:
        summary.write("| Result | Check | Detail |\n| --- | --- | --- |\n")
        for status, name, detail in results:
            summary.write(f"| {status} | {name} | {detail} |\n")


def main():
    for section in (network_checks, identity_checks, container_checks, hardening_checks,
                    work_boundary_checks, private_443_inventory, gpu_checks, aws_checks):
        print(f"\n== {section.__name__} ==")
        try:
            section()
        except Exception as error:  # a crashed section must not hide the others
            record("FAIL", f"{section.__name__} crashed", f"{type(error).__name__}: {error}")
    write_summary()
    failures = [r for r in results if r[0] == "FAIL"]
    print(f"\n{len(results) - len(failures)} not failed, {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
