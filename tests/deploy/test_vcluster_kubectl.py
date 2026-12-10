# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the vCluster setup retries and the port-forward watchdog with fake
kubectl, helm, curl, timeout, sleep and date, and no cluster. The fakes cut most
waits short. The process-group tests at the end of the file run the real timeout
and sleep, and a few other tests wait 1 to 2 s for real."""

import base64
import fnmatch
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import yaml

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.timeout(10),
]

REPO = Path(__file__).resolve().parents[2]
ACTIONS = REPO / ".github/actions"
SCRIPTS = REPO / ".github/scripts"
RETRY_SCRIPT = SCRIPTS / "retry_kubectl.sh"
WATCHDOG_SCRIPT = SCRIPTS / "vcluster_port_forward_watchdog.sh"
STATE_SCRIPT = SCRIPTS / "show_vcluster_port_forward_state.sh"
MARKER = "::warning title=ci-retry::"
OWN_PENDING = "retry_helm: the pending revision may come from this call"

# stderr of setup failures seen in CI, as kubectl and helm printed it.
EOF_ON_APPLY = "Unable to connect to the server: unexpected EOF"
HELM_EOF_THEN_REFUSED = (
    'Error: could not get server version from Kubernetes: Get "https://127.0.0.1:8443/version?timeout=32s": '
    "dial tcp 127.0.0.1:8443: connect: connection refused - error from a previous attempt: unexpected EOF"
)
OPENAPI_CLIENT_TIMEOUT = (
    'E1209 20:11:09.328148     251 request.go:1196] "Unexpected error when reading response body" '
    'err="context deadline exceeded (Client.Timeout or context cancellation while reading body)"\n'
    'error: error validating "STDIN": error validating data: failed to download openapi: unexpected error '
    "when reading response body. Please retry. Original error: net/http: request canceled "
    "(Client.Timeout or context cancellation while reading body); if you choose to ignore these errors, "
    "turn validation off with --validate=false"
)
HELM_OPENAPI_REFUSED = (
    'Error: unable to build kubernetes objects from release manifest: error validating "": error validating '
    'data: failed to download openapi: Get "https://127.0.0.1:8443/openapi/v2?timeout=32s": dial tcp '
    "127.0.0.1:8443: connect: connection refused"
)
# helm stops at its reachability check, before it reads or writes the release.
HELM_UNREACHABLE_EOF = 'Error: Kubernetes cluster unreachable: Get "https://127.0.0.1:8443/version": unexpected EOF'
# helm's check for resources that already exist, also before the release write.
HELM_RESOURCE_CHECK_REFUSED = (
    "Error: Unable to continue with install: could not get information about the resource "
    'ValidatingWebhookConfiguration "dynamo-platform-dynamo-operator-validating" in namespace "": Get '
    '"https://127.0.0.1:8443/apis/admissionregistration.k8s.io/v1/validatingwebhookconfigurations/'
    'dynamo-platform-dynamo-operator-validating": dial tcp 127.0.0.1:8443: connect: connection refused - '
    "error from a previous attempt: unexpected EOF"
)
# More errors from before the release write, from the census logs: the
# install of the chart's crds/ files, the API group read, and a lookup call
# in template rendering.
HELM_CRD_INSTALL_EOF = (
    "Error: failed to install CRD crds/grove.io_podcliques.yaml: 1 error occurred:\n"
    '\t* Post "https://127.0.0.1:8443/apis/apiextensions.k8s.io/v1/customresourcedefinitions'
    '?fieldManager=helm": unexpected EOF'
)
HELM_API_VERSIONS_REFUSED = (
    "Error: could not get apiVersions from Kubernetes: could not get apiVersions from Kubernetes: "
    'Get "https://127.0.0.1:8443/apis?timeout=32s": dial tcp 127.0.0.1:8443: connect: connection '
    "refused - error from a previous attempt: unexpected EOF"
)
HELM_TEMPLATE_LOOKUP_EOF = (
    "Error: template: dynamo-platform/charts/grove/templates/webhook-server-cert-secret.yaml:9:23: "
    'executing "dynamo-platform/charts/grove/templates/webhook-server-cert-secret.yaml" at <lookup '
    '"v1" "Secret" .Release.Namespace "grove-webhook-server-cert">: error calling lookup: unable to '
    "get apiresource from unstructured: /v1, Kind=Secret: unexpected error when reading response "
    "body. Please retry. Original error: unexpected EOF"
)
# The namespace build of --create-namespace, from the census logs.
HELM_CREATE_NAMESPACE_OPENAPI_REFUSED = (
    'Error: error validating "": error validating data: failed to download openapi: Get '
    '"https://127.0.0.1:8443/openapi/v2?timeout=32s": dial tcp 127.0.0.1:8443: connect: connection '
    "refused"
)
# The release history read after the reachability check. The text comes from
# helm's secrets driver; the census logs have no example.
HELM_HISTORY_QUERY_REFUSED = (
    'Error: query: failed to query with labels: Get "https://127.0.0.1:8443/api/v1/namespaces/'
    'default/secrets?labelSelector=name%3Ddynamo-platform%2Cowner%3Dhelm": dial tcp 127.0.0.1:8443: '
    "connect: connection refused"
)
# The release record write lost its answer: the record may exist.
HELM_RELEASE_WRITE_EOF = (
    "Error: create: failed to create: unexpected error when reading response body. Please retry. "
    "Original error: unexpected EOF"
)
# helm builds hooks after it writes the release, and downloads OpenAPI for them.
HELM_HOOK_OPENAPI_REFUSED = (
    "Error: failed pre-install: unable to build kubernetes object for pre-install hook "
    'dynamo-platform/templates/upgrade-preflight/upgrade-path.yaml: error validating "": error validating '
    'data: failed to download openapi: Get "https://127.0.0.1:8443/openapi/v2?timeout=32s": dial tcp '
    "127.0.0.1:8443: connect: connection refused"
)
# The purge of helm uninstall deletes revisions oldest first. When the delete of
# the newest one loses its answer, the release is gone but helm fails. The text
# comes from helm's uninstall action and secrets driver; the census logs have
# no example.
HELM_UNINSTALL_PURGE_EOF = (
    "Error: uninstallation completed with 1 error(s): uninstall: Failed to purge the release: "
    'Delete "https://127.0.0.1:8443/api/v1/namespaces/default/secrets/sh.helm.release.v1.dynamo-platform.v4": '
    "unexpected EOF"
)

TRANSIENT_ERRORS = {
    "eof-on-apply": EOF_ON_APPLY,
    "helm-eof-then-refused": HELM_EOF_THEN_REFUSED,
    "openapi-client-timeout": OPENAPI_CLIENT_TIMEOUT,
    "helm-openapi-refused": HELM_OPENAPI_REFUSED,
    "eof": "Unable to connect to the server: EOF",
    "refused": "The connection to the server 127.0.0.1:8443 was refused - did you specify the right host or port?",
    "reset": "Unable to connect to the server: read: connection reset by peer",
    "tls-timeout": "Unable to connect to the server: net/http: TLS handshake timeout",
    "deadline": "Unable to connect to the server: context deadline exceeded",
    "request-canceled": "Unable to connect to the server: net/http: request canceled "
    "(Client.Timeout exceeded while awaiting headers)",
    "http2-lost": "Unable to connect to the server: http2: client connection lost",
    "io-timeout": "Unable to connect to the server: dial tcp 127.0.0.1:8443: i/o timeout",
    "url-eof": 'error: unable to recognize "/tmp/manifest": Get "https://127.0.0.1:8443/api?timeout=32s": EOF',
    "url-deadline": 'Error: Kubernetes cluster unreachable: Get "https://127.0.0.1:8443/version": '
    "context deadline exceeded",
    "url-tls-timeout": 'Error: Kubernetes cluster unreachable: Get "https://127.0.0.1:8443/version": '
    "net/http: TLS handshake timeout",
    "unavailable": "Error from server (ServiceUnavailable): the server is currently unable to handle the request",
    "etcd-timeout": "Error from server: etcdserver: request timed out",
    # From CI logs; the round-1 pattern did not retry these.
    "previous-attempt-eof": 'error: Get "https://127.0.0.1:8443/apis/storage.k8s.io/v1/storageclasses/azurefile-csi": '
    "dial tcp 127.0.0.1:8443: connect: connection refused - error from a previous attempt: EOF",
    "teleport-timeout": 'Error from server (Timeout): Teleport proxy failed to connect to "kube" agent '
    '"remote.kube.proxy.teleport.cluster.local" over direct dial:',
    "record-release-eof": "failed to record the release: update: failed to update: unexpected error when "
    "reading response body. Please retry. Original error: unexpected EOF",
    "reading-body-eof": "error: unexpected error when reading response body. Please retry. "
    "Original error: unexpected EOF",
    "create-reading-body-eof": "Error: create: failed to create: unexpected error when reading response body. "
    "Please retry. Original error: unexpected EOF",
    "openapi-server-timeout": 'error: error validating "STDIN": error validating data: failed to download '
    "openapi: the server was unable to return a response in the time allotted, but may still be "
    "processing the request",
    "helm-hook-refused": "Error: failed pre-install: warning: Hook pre-install "
    "dynamo-platform/templates/upgrade-preflight/upgrade-path.yaml failed: 1 error occurred:\n"
    '\t* Post "https://127.0.0.1:8443/api/v1/namespaces/default/serviceaccounts?fieldManager=helm": '
    "dial tcp 127.0.0.1:8443: connect: connection refused",
    "helm-unreachable-eof": HELM_UNREACHABLE_EOF,
    "helm-resource-check-refused": HELM_RESOURCE_CHECK_REFUSED,
    "helm-hook-openapi-refused": HELM_HOOK_OPENAPI_REFUSED,
    "helm-history-query-refused": HELM_HISTORY_QUERY_REFUSED,
    "helm-crd-install-eof": HELM_CRD_INSTALL_EOF,
    "helm-api-versions-refused": HELM_API_VERSIONS_REFUSED,
    "helm-template-lookup-eof": HELM_TEMPLATE_LOOKUP_EOF,
    "helm-create-namespace-openapi-refused": HELM_CREATE_NAMESPACE_OPENAPI_REFUSED,
    # The OpenAPI download is retried for each transport cause.
    "openapi-eof": 'error: error validating "STDIN": error validating data: failed to download openapi: '
    'Get "https://10.0.0.1:443/openapi/v2?timeout=32s": unexpected EOF',
    "openapi-reset": 'error: error validating "STDIN": error validating data: failed to download openapi: '
    'Get "https://10.0.0.1:443/openapi/v2?timeout=32s": read tcp 10.0.0.2:51234->10.0.0.1:443: read: '
    "connection reset by peer",
    "openapi-io-timeout": 'error: error validating "STDIN": error validating data: failed to download openapi: '
    'Get "https://10.0.0.1:443/openapi/v2?timeout=32s": dial tcp 10.0.0.1:443: i/o timeout',
    "openapi-tls-timeout": 'error: error validating "STDIN": error validating data: failed to download '
    'openapi: Get "https://10.0.0.1:443/openapi/v2?timeout=32s": net/http: TLS handshake timeout',
    "openapi-deadline": 'error: error validating "STDIN": error validating data: failed to download openapi: '
    'Get "https://10.0.0.1:443/openapi/v2?timeout=32s": context deadline exceeded',
}

WEBHOOK_BUSY = (
    'Internal error occurred: failed calling webhook "validate.nvidia.com": failed to call webhook: Post '
    '"https://dynamo-webhook.default.svc:443/validate?timeout=10s": the server is currently unable to '
    "handle the request"
)

PERMANENT_ERRORS = {
    "forbidden": "Error from server (Forbidden): namespaces is forbidden",
    "already-exists": 'Error from server (AlreadyExists): namespaces "dynamo" already exists',
    "not-found": 'Error from server (NotFound): namespaces "dynamo" not found',
    "invalid": 'Error from server (Invalid): PersistentVolume "model-cache" is invalid: '
    "spec.capacity: Required value",
    "parse-eof": "error: error parsing manifest: unexpected EOF",
    "wait-timeout": "error: timed out waiting for the condition",
    # A webhook that refuses a connection is still an answer to the request.
    "webhook-refused": 'Error from server (InternalError): error when creating "cache.yaml": Internal error '
    'occurred: failed calling webhook "validate.nvidia.com": failed to call webhook: Post '
    '"https://dynamo-webhook.default.svc:443/validate?timeout=10s": dial tcp 10.0.12.7:443: connect: '
    "connection refused",
    # One rejected object fails the apply even after the tunnel comes back.
    "forbidden-and-eof": "Error from server (Forbidden): namespaces is forbidden\n"
    + EOF_ON_APPLY,
    # A watch that lost its tunnel logs through klog; the wait itself timed out.
    "wait-timeout-after-klog-refused": "W1209 20:11:09.328148     251 reflector.go:561] failed to list: Get "
    '"https://127.0.0.1:8443/apis": dial tcp 127.0.0.1:8443: connect: connection refused\n'
    "error: timed out waiting for the condition on customresourcedefinitions/dgdr.nvidia.com",
    # The same klog line in color is still a log line.
    "wait-timeout-after-colored-klog-refused": "\x1b[33mW1209 20:11:09.328148     251 reflector.go:561] "
    'failed to list: Get "https://127.0.0.1:8443/apis": dial tcp 127.0.0.1:8443: connect: connection '
    "refused\x1b[0m\nerror: timed out waiting for the condition",
    # A webhook error that quotes the busy answer is still a webhook error.
    "webhook-quotes-busy": 'Error from server (InternalError): error when creating "cache.yaml": '
    + WEBHOOK_BUSY,
    # helm prints server answers without kubectl's "Error from server".
    "helm-webhook-quotes-busy": "Error: INSTALLATION FAILED: " + WEBHOOK_BUSY,
    "helm-webhook-denied-reset": 'Error: INSTALLATION FAILED: admission webhook "validate.nvidia.com" denied '
    'the request: Get "https://10.0.12.7:443/check": read: connection reset by peer',
    # A busy answer on one line does not excuse a webhook answer on another.
    "busy-and-webhook": "Error from server (ServiceUnavailable): the server is currently unable to handle the "
    "request\nError from server (InternalError): " + WEBHOOK_BUSY,
    # From CI logs: configuration and permission errors.
    "x509": "Unable to connect to the server: x509: certificate signed by unknown authority",
    "dns": "Unable to connect to the server: dial tcp: lookup api.example.invalid on 10.0.0.10:53: no such host",
    "unauthorized": "error: You must be logged in to the server (Unauthorized)",
    "storageclass-not-found": 'Error from server (NotFound): storageclasses.storage.k8s.io "azurefile-csi" '
    "not found",
    "chart-not-found": 'Error: INSTALLATION FAILED: chart "snapshot" matching 9.9.9 not found',
    "pending-operation": "Error: UPGRADE FAILED: another operation (install/upgrade/rollback) is in progress",
    # An OpenAPI download that fails on a certificate, credentials or DNS
    # fails the same way on every attempt.
    "openapi-x509": 'error: error validating "STDIN": error validating data: failed to download openapi: '
    'Get "https://127.0.0.1:8443/openapi/v2?timeout=32s": tls: failed to verify certificate: x509: '
    "certificate signed by unknown authority; if you choose to ignore these errors, turn validation off "
    "with --validate=false",
    "openapi-unauthorized": 'error: error validating "STDIN": error validating data: failed to download '
    "openapi: the server has asked for the client to provide credentials; if you choose to ignore these "
    "errors, turn validation off with --validate=false",
    "openapi-forbidden": 'error: error validating "STDIN": error validating data: failed to download '
    'openapi: forbidden: User "system:anonymous" cannot get path "/openapi/v2"; if you choose to ignore '
    "these errors, turn validation off with --validate=false",
    "openapi-no-such-host": 'error: error validating "STDIN": error validating data: failed to download '
    'openapi: Get "https://api.example.invalid/openapi/v2?timeout=32s": dial tcp: lookup '
    "api.example.invalid on 10.0.0.10:53: no such host; if you choose to ignore these errors, turn "
    "validation off with --validate=false",
    # A busy answer that names a webhook is still a webhook's answer.
    "busy-webhook-denied": 'Error from server (ServiceUnavailable): error when creating "cache.yaml": '
    'admission webhook "vpvc.kb.io" denied the request: the server is currently unable to handle the '
    "request",
    # A busy answer that another answer only quotes is not a busy answer.
    "busy-answer-quoted": 'Error from server (Forbidden): error when creating "cache.yaml": pods "x" is '
    "forbidden: error looking up service account default/default: Error from server "
    "(ServiceUnavailable): the server is currently unable to handle the request",
}


@pytest.fixture(autouse=True, params=[False, True], ids=["clean", "bash-startup"])
def shell_startup_environment(request, tmp_path, monkeypatch):
    for name in ("BASH_ENV", "ENV"):
        monkeypatch.delenv(name, raising=False)
    if request.param:
        startup = tmp_path / "bashrc"
        startup.write_text('echo "${PS1:?unexpected shell startup}"\nexit 99\n')
        monkeypatch.delenv("PS1", raising=False)
        monkeypatch.setenv("BASH_ENV", str(startup))
        monkeypatch.setenv("ENV", str(startup))


# A test that starts no shell runs once: only a shell reads BASH_ENV or ENV.
starts_no_shell = pytest.mark.parametrize(
    "shell_startup_environment", [False], ids=["clean"], indirect=True
)


def shell_environment():
    # CI images may source interactive configuration through BASH_ENV. These
    # subprocesses test standalone scripts and must not execute that startup code.
    return {k: v for k, v in os.environ.items() if k not in {"BASH_ENV", "ENV"}}


def write_executable(path, text):
    path.write_text(text)
    path.chmod(0o755)


# Records every call. Calls whose arguments contain FAIL_MATCH fail with ERROR
# FAILURES times; RESPONSES maps an argument substring to the stdout of a call.
# ADVANCE moves the fake clock by that many seconds in each of the first
# ADVANCE_CALLS calls, as a slow call would. With KILLED, a call that would
# fail dies of SIGKILL instead. ABSENT lists [substring, error, time] triples:
# a matching call fails with that error until the fake clock reaches the time
# (null: never), as for an object nobody has created yet. With
# --ignore-not-found, a NotFound error prints nothing and succeeds.
KUBECTL_STUB = """
import json, os, pathlib, sys
state = pathlib.Path(os.environ['CALLS'])
calls = json.loads(state.read_text()) if state.exists() else []
args = sys.argv[1:]
manifest = None
for index, arg in enumerate(args):
    if arg in ('-f', '--filename') and index + 1 < len(args):
        manifest = args[index + 1]
    elif arg.startswith(('-f=', '--filename=')):
        manifest = arg.split('=', 1)[1]
    elif arg.startswith('-f') and not arg.startswith('--'):
        # kubectl also reads "-f-" and "-f<path>".
        manifest = arg[2:]
payload = None
if manifest is not None:
    payload = sys.stdin.read() if manifest == '-' else pathlib.Path(manifest).read_text()
calls.append({'args': args, 'payload': payload, 'manifest': manifest})
state.write_text(json.dumps(calls))
if len(calls) <= int(os.environ.get('ADVANCE_CALLS', '1000')):
    clock = pathlib.Path(os.environ['CLOCK'])
    now = int(clock.read_text()) if clock.exists() else 0
    clock.write_text(str(now + int(os.environ.get('ADVANCE', '0'))))
match = os.environ.get('FAIL_MATCH', '')
joined = ' '.join(args)
matching = [c for c in calls if match in ' '.join(c['args'])]
if match in joined and len(matching) <= int(os.environ.get('FAILURES', '0')):
    if os.environ.get('KILLED'):
        os.kill(os.getpid(), 9)
    sys.stdout.write(os.environ.get('FAIL_STDOUT', ''))
    print(os.environ['ERROR'], file=sys.stderr)
    sys.exit(7)
for needle, error, present_at in json.loads(os.environ.get('ABSENT', '[]')):
    clock = pathlib.Path(os.environ['CLOCK'])
    now = int(clock.read_text()) if clock.exists() else 0
    if needle in joined and (present_at is None or now < present_at):
        if '--ignore-not-found' in args and '(NotFound)' in error:
            sys.exit(0)
        print(error, file=sys.stderr)
        sys.exit(1)
for needle, text in json.loads(os.environ.get('RESPONSES', '[]')):
    if needle in joined:
        print(text)
        break
else:
    print('ok')
"""

# A release history kept in HELM_STATE, starting from REVISIONS.
# upgrade/install fails FAILURES times with ERROR, after moving the fake clock
# by UPGRADE_ADVANCE seconds. A failed attempt can mark
# the deployed revision superseded (SUPERSEDE_ON_FAIL) and leave a
# LEAVE_PENDING revision behind. Like helm, it refuses a release with a
# pending revision, and one that is uninstalling. uninstall fails
# UNINSTALL_FAILURES times and leaves the release uninstalling. After
# STATUS_DEPLOYED_AFTER status calls, the newest revision is deployed.
# With KILLED, a failing upgrade/install dies of SIGKILL instead. With
# UNINSTALL_PURGED_ERROR, a failing uninstall purges the release and then
# fails with that error.
HELM_STUB = """
import json, os, pathlib, sys
path = pathlib.Path(os.environ['HELM_STATE'])
if path.exists():
    state = json.loads(path.read_text())
else:
    state = {'calls': [], 'revisions': json.loads(os.environ.get('REVISIONS', '[]'))}
args = sys.argv[1:]
state['calls'].append({'args': args, 'kubeconfig': os.environ.get('KUBECONFIG')})
revisions = state['revisions']
code = 0

def fail(message):
    global code
    print(message, file=sys.stderr)
    code = 1

def count(*commands):
    return len([c for c in state['calls'] if c['args'][0] in commands])

def add(status):
    revisions.append({'revision': revisions[-1]['revision'] + 1 if revisions else 1, 'status': status})

def supersede():
    for revision in revisions:
        if revision['status'] == 'deployed':
            revision['status'] = 'superseded'

latest = revisions[-1]['status'] if revisions else None
command = args[0]
if command == 'history':
    if os.environ.get('HISTORY_ERROR'):
        fail(os.environ['HISTORY_ERROR'])
    elif str(count('history')) in os.environ.get('HISTORY_FAIL_AT', '').split(','):
        fail(os.environ['HISTORY_FAIL_ERROR'])
    elif not revisions:
        fail('Error: release: not found')
    else:
        print(json.dumps(revisions[-1:] if '--max' in args else revisions))
elif command == 'rollback':
    if os.environ.get('ROLLBACK_ERROR'):
        fail(os.environ['ROLLBACK_ERROR'])
    else:
        supersede()
        add('deployed')
        print('Rollback was a success! Happy Helming!')
elif (command == 'uninstall' and os.environ.get('UNINSTALL_PURGED_ERROR')
        and count('uninstall') <= int(os.environ.get('UNINSTALL_FAILURES', '0'))):
    revisions.clear()
    fail(os.environ['UNINSTALL_PURGED_ERROR'])
elif command == 'uninstall':
    if count('uninstall') <= int(os.environ.get('UNINSTALL_FAILURES', '0')):
        if revisions:
            revisions[-1]['status'] = 'uninstalling'
        fail('Error: uninstall: unexpected error when reading response body. Please retry. '
             'Original error: unexpected EOF')
    elif not revisions:
        fail('Error: uninstall: Release not loaded: release: not found')
    else:
        revisions.clear()
        print('release uninstalled')
elif command == 'status':
    if revisions and count('status') > int(os.environ.get('STATUS_DEPLOYED_AFTER', '1000000')):
        revisions[-1]['status'] = 'deployed'
    if revisions:
        print(json.dumps({'info': {'status': revisions[-1]['status']}}))
    else:
        fail('Error: release: not found')
elif command in ('upgrade', 'install'):
    name = next(arg for arg in args[1:] if not arg.startswith('-'))
    if count('upgrade', 'install') <= int(os.environ.get('FAILURES', '0')):
        if os.environ.get('UPGRADE_ADVANCE'):
            clock = pathlib.Path(os.environ['CLOCK'])
            now = int(clock.read_text()) if clock.exists() else 0
            clock.write_text(str(now + int(os.environ['UPGRADE_ADVANCE'])))
        for line in os.environ.get('DEBUG_LINES', '').splitlines():
            print(line, file=sys.stderr)
        if os.environ.get('SUPERSEDE_ON_FAIL'):
            supersede()
        if os.environ.get('LEAVE_PENDING'):
            add(os.environ['LEAVE_PENDING'])
        if os.environ.get('KILLED'):
            path.write_text(json.dumps(state))
            os.kill(os.getpid(), 9)
        fail(os.environ['ERROR'])
    elif latest and latest.startswith('pending'):
        fail('Error: UPGRADE FAILED: another operation (install/upgrade/rollback) is in progress')
    elif latest == 'uninstalling':
        fail(f'Error: UPGRADE FAILED: "{name}" has no deployed releases')
    else:
        supersede()
        add('deployed')
        print('Release has been upgraded. Happy Helming!')
else:
    print('ok')
path.write_text(json.dumps(state))
sys.exit(code)
"""

# Records its arguments and runs the command. When the command moved the fake
# clock past the limit, it sets the clock to the limit and exits with 124.
# With IGNORE_TERM, the command ignores SIGTERM: the clock moves on by the
# --kill-after delay, and timeout exits with 137 after its SIGKILL.
TIMEOUT_STUB = """#!/bin/sh
printf '%s\\n' "$*" >> "$TIMEOUTS"
kill_after=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --kill-after=*) kill_after=${1#--kill-after=}; kill_after=${kill_after%s}; shift ;;
        -k|-s) shift 2 ;;
        -*) shift ;;
        *) break ;;
    esac
done
limit=$1
shift
case "$limit" in
    *m) limit=$(( ${limit%m} * 60 )) ;;
    *s) limit=${limit%s} ;;
esac
before=$(cat "$CLOCK" 2>/dev/null || echo 0)
"$@"
status=$?
after=$(cat "$CLOCK" 2>/dev/null || echo 0)
if [ $(( after - before )) -gt "$limit" ]; then
    if [ -n "${IGNORE_TERM:-}" ]; then
        echo $(( before + limit + kill_after )) > "$CLOCK"
        exit 137
    fi
    echo $(( before + limit )) > "$CLOCK"
    exit 124
fi
exit "$status"
"""

# Records the wait and moves the fake clock instead of waiting.
# OVERSLEEP adds that many seconds, as when the runner pauses the shell.
SLEEP_STUB = """#!/bin/sh
printf '%s\\n' "$1" >> "$DELAYS"
now=$(cat "$CLOCK" 2>/dev/null || echo 0)
echo $(( now + ${1%.*} + ${OVERSLEEP:-0} )) > "$CLOCK"
"""

# Reads the fake clock for "date +%s".
DATE_STUB = """#!/bin/sh
if [ "$*" = "+%s" ]; then
    cat "$CLOCK" 2>/dev/null || echo 0
else
    exec /bin/date "$@"
fi
"""


@pytest.fixture
def stubs(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    write_executable(bin_dir / "kubectl", f"#!{sys.executable}\n{KUBECTL_STUB}")
    write_executable(bin_dir / "helm", f"#!{sys.executable}\n{HELM_STUB}")
    write_executable(bin_dir / "timeout", TIMEOUT_STUB)
    write_executable(bin_dir / "sleep", SLEEP_STUB)
    write_executable(bin_dir / "date", DATE_STUB)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    for variable, name in {
        "CALLS": "calls.json",
        "HELM_STATE": "helm.json",
        "DELAYS": "delays",
        "CLOCK": "clock",
        "TIMEOUTS": "timeouts",
    }.items():
        monkeypatch.setenv(variable, str(tmp_path / name))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    return tmp_path


def kubectl_calls(tmp_path):
    return json.loads((tmp_path / "calls.json").read_text())


def helm_state(tmp_path):
    return json.loads((tmp_path / "helm.json").read_text())


def helm_calls(tmp_path):
    return helm_state(tmp_path)["calls"]


def helm_commands(tmp_path):
    return [call["args"][0] for call in helm_calls(tmp_path)]


def lines(path):
    return path.read_text().splitlines() if path.exists() else []


def delays(tmp_path):
    return lines(tmp_path / "delays")


def timeouts(tmp_path):
    return lines(tmp_path / "timeouts")


def clock(tmp_path):
    path = tmp_path / "clock"
    return int(path.read_text()) if path.exists() else 0


def marker_lines(output):
    return [line for line in output.splitlines() if line.startswith(MARKER)]


def run_bash(script, *args, env=None, stdin=None):
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script, "test", str(RETRY_SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=8,
        env=env or shell_environment(),
        input=stdin,
    )


def run_retry(*args, stdin=None):
    return run_bash('source "$1"; shift; retry_kubectl "$@"', *args, stdin=stdin)


# "bare" keeps errexit active inside the function; "or-exit" suspends it.
CALL_FORMS = {
    "bare": 'source "$1"; shift; KUBECONFIG="$KC" retry_helm "$@"',
    "or-exit": 'source "$1"; shift; KUBECONFIG="$KC" retry_helm "$@" || exit "$?"',
}


def run_helm_retry(tmp_path, *args, form="bare"):
    env = shell_environment()
    env["KC"] = str(tmp_path / "kubeconfig-vcluster")
    return run_bash(CALL_FORMS[form], *args, env=env)


HELM_ARGS = (
    "dynamo-platform",
    "default",
    "--",
    "upgrade",
    "--install",
    "dynamo-platform",
    ".",
)


@pytest.mark.parametrize(
    "error", list(TRANSIENT_ERRORS.values()), ids=list(TRANSIENT_ERRORS)
)
def test_recovers_connection_failure(stubs, monkeypatch, error):
    monkeypatch.setenv("ERROR", error)
    monkeypatch.setenv("FAILURES", "1")
    manifest = stubs / "manifest.yaml"
    manifest.write_text("kind: Namespace\n")

    result = run_retry("apply", "-f", str(manifest))

    assert result.returncode == 0, result.stderr
    calls = kubectl_calls(stubs)
    assert len(calls) == 2
    assert all(call["payload"] == manifest.read_text() for call in calls)
    assert all("--request-timeout=30s" in call["args"] for call in calls)
    assert delays(stubs) == ["5"]
    assert marker_lines(result.stderr) == [
        f"{MARKER}kubectl attempt 2/6 starts after a transport error"
    ]
    assert (
        "kubectl attempt 1/6 failed with a transport error; waiting 5s" in result.stderr
    )
    # Each attempt runs under timeout, which signals the attempt's own group.
    assert (
        timeouts(stubs)
        == [f"--kill-after=5s 90s kubectl --request-timeout=30s apply -f {manifest}"]
        * 2
    )


def test_stops_after_six_attempts(stubs, monkeypatch):
    monkeypatch.setenv("ERROR", EOF_ON_APPLY)
    monkeypatch.setenv("FAILURES", "10")
    manifest = stubs / "manifest.yaml"
    manifest.write_text("kind: PersistentVolume\n")

    result = run_retry("apply", "-f", str(manifest))

    assert result.returncode == 7
    calls = kubectl_calls(stubs)
    assert len(calls) == 6
    assert all(call["payload"] == "kind: PersistentVolume\n" for call in calls)
    assert delays(stubs) == ["5", "10", "15", "20", "30"]
    assert len(marker_lines(result.stderr)) == 5
    assert (
        "kubectl attempt 6/6 failed with a transport error; no attempts are left"
        in result.stderr
    )


@pytest.mark.parametrize(
    "error", list(PERMANENT_ERRORS.values()), ids=list(PERMANENT_ERRORS)
)
def test_does_not_retry_non_connection_errors(stubs, monkeypatch, error):
    monkeypatch.setenv("ERROR", error)
    monkeypatch.setenv("FAILURES", "10")

    result = run_retry("get", "namespaces")

    assert result.returncode == 7
    assert len(kubectl_calls(stubs)) == 1
    assert delays(stubs) == []
    assert marker_lines(result.stderr) == []


def test_retried_output_stays_out_of_stdout(stubs, monkeypatch):
    monkeypatch.setenv("ERROR", EOF_ON_APPLY)
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv(
        "FAIL_STDOUT", "persistentvolume/model-cache serverside-applied\n"
    )

    result = run_retry("get", "pv", "model-cache", "-o", "name")

    assert result.returncode == 0, result.stderr
    assert result.stdout == "ok\n"
    assert "persistentvolume/model-cache serverside-applied" in result.stderr


# The call fails when its output cannot reach stdout, and the command, which
# succeeded, does not run again. "|| exit" suspends errexit in retry_kubectl,
# as retry_helm does around its attempts.
@pytest.mark.parametrize(
    "redirect",
    [
        pytest.param(
            ">/dev/full",
            marks=pytest.mark.skipif(
                not Path("/dev/full").exists(), reason="needs /dev/full"
            ),
        ),
        ">&-",
    ],
    ids=["disk-full", "stdout-closed"],
)
@pytest.mark.parametrize(
    "call,args,runs",
    [
        (
            'retry_kubectl "$@" {} || exit "$?"',
            ("get", "ns"),
            ["--kill-after=5s 90s kubectl --request-timeout=30s get ns"],
        ),
        (
            'KUBECONFIG="$KC" retry_helm "$@" {}',
            HELM_ARGS,
            [
                "--kill-after=5s 60s helm history dynamo-platform --namespace default --output json",
                "--kill-after=5s 420s helm upgrade --install dynamo-platform .",
            ],
        ),
    ],
    ids=["kubectl", "helm"],
)
def test_failed_stdout_copy_fails_the_call_without_a_retry(
    stubs, redirect, call, args, runs
):
    env = shell_environment()
    env["KC"] = str(stubs / "kubeconfig-vcluster")

    result = run_bash('source "$1"; shift; ' + call.format(redirect), *args, env=env)

    assert result.returncode == 1, result.stderr
    assert timeouts(stubs) == runs


def test_retries_an_attempt_stopped_at_its_limit(stubs, monkeypatch):
    # The first call hangs for 100 s; timeout stops it at 90 s.
    monkeypatch.setenv("ADVANCE", "100")
    monkeypatch.setenv("ADVANCE_CALLS", "1")

    result = run_retry("get", "ns")

    assert result.returncode == 0, result.stderr
    assert len(kubectl_calls(stubs)) == 2
    assert marker_lines(result.stderr) == [
        f"{MARKER}kubectl attempt 2/6 starts after an attempt stopped at its time limit"
    ]
    assert (
        "kubectl attempt 1/6 was stopped at its 90s limit; waiting 5s" in result.stderr
    )


# timeout exits with 137 when its SIGKILL ends a command that ignored SIGTERM
# at the limit, and also when another SIGKILL ends the command early.
@pytest.mark.parametrize(
    "env,outcome,failure",
    [
        (
            {"ADVANCE": "100", "ADVANCE_CALLS": "1", "IGNORE_TERM": "1"},
            "was stopped at its 90s limit",
            "an attempt stopped at its time limit",
        ),
        (
            {"KILLED": "1", "FAILURES": "1"},
            "was killed by a signal before its 90s limit",
            "an attempt killed by a signal before its time limit",
        ),
    ],
    ids=["at-the-limit", "before-the-limit"],
)
def test_sigkill_counts_as_the_time_limit_only_at_the_limit(
    stubs, monkeypatch, env, outcome, failure
):
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    result = run_retry("get", "ns")

    assert result.returncode == 0, result.stderr
    assert len(kubectl_calls(stubs)) == 2
    assert f"kubectl attempt 1/6 {outcome}; waiting 5s" in result.stderr
    assert marker_lines(result.stderr) == [
        f"{MARKER}kubectl attempt 2/6 starts after {failure}"
    ]


def test_hanging_attempts_end_within_the_retry_window(stubs, monkeypatch):
    # Every call runs 150 s and then fails with Client.Timeout, as kubectl did
    # when it retried its own discovery. Without a limit, six attempts took 981 s.
    monkeypatch.setenv("ADVANCE", "150")
    monkeypatch.setenv("FAILURES", "10")
    monkeypatch.setenv("ERROR", OPENAPI_CLIENT_TIMEOUT)

    result = run_retry("get", "ns")

    assert result.returncode == 124
    # 90 s, wait 5, 90 s, wait 10, 90 s: a fourth attempt would start at 300 s.
    assert len(kubectl_calls(stubs)) == 3
    assert delays(stubs) == ["5", "10"]
    assert clock(stubs) == 285
    assert (
        "kubectl attempt 3/6 was stopped at its 90s limit; not retrying: attempt 4 "
        "would start after the 200s retry window" in result.stderr
    )


def test_slow_transport_failures_end_within_the_retry_window(stubs, monkeypatch):
    monkeypatch.setenv("ERROR", EOF_ON_APPLY)
    monkeypatch.setenv("FAILURES", "10")
    monkeypatch.setenv("ADVANCE", "60")

    result = run_retry("get", "ns")

    assert result.returncode == 7
    # Attempts end at 60, 125 and 195 s; the next wait would end at 210 s.
    assert len(kubectl_calls(stubs)) == 3
    assert delays(stubs) == ["5", "10"]
    assert clock(stubs) == 195


# The first attempt fails at 194 s, so its 5 s wait may start. A runner that
# pauses the shell can end that wait after the 200 s window.
@pytest.mark.parametrize(
    "oversleep,code,calls",
    [("0", 0, 2), ("1", 0, 2), ("2", 7, 1)],
    ids=["wait-ends-at-199", "wait-ends-at-200", "wait-ends-at-201"],
)
def test_no_retry_starts_after_a_wait_that_ends_past_the_window(
    stubs, monkeypatch, oversleep, code, calls
):
    monkeypatch.setenv("ERROR", EOF_ON_APPLY)
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv("ADVANCE", "194")
    monkeypatch.setenv("ADVANCE_CALLS", "1")
    monkeypatch.setenv("OVERSLEEP", oversleep)

    # The attempt limit is 210 s: kubectl's 120 s plus 90 s.
    result = run_retry("wait", "--for=condition=established", "crd/x", "--timeout=120s")

    assert result.returncode == code, result.stderr
    assert len(kubectl_calls(stubs)) == calls
    assert delays(stubs) == ["5"]
    assert clock(stubs) == 199 + int(oversleep)
    assert len(marker_lines(result.stderr)) == calls - 1
    assert (
        "kubectl: not retrying: the wait before attempt 2 ended after the 200s retry window"
        in result.stderr
    ) == (calls == 1)


@pytest.mark.parametrize(
    "args,limit",
    [
        (("get", "ns"), "90s"),
        # The calls in shared-dgdr-deploy-test.yml.
        (("wait", "--for=condition=established", "crd/x", "--timeout=120s"), "210s"),
        (
            (
                "delete",
                "namespace",
                "dgdr",
                "--ignore-not-found",
                "--wait=true",
                "--timeout=5m",
            ),
            "390s",
        ),
        (("delete", "namespace", "dgdr", "--timeout", "0"), "90s"),
    ],
    ids=["no-timeout", "wait", "delete-namespace", "zero"],
)
def test_kubectl_attempt_limit_follows_kubectl_timeout(stubs, args, limit):
    result = run_retry(*args)

    assert result.returncode == 0, result.stderr
    assert timeouts(stubs) == [
        f"--kill-after=5s {limit} kubectl --request-timeout=30s {' '.join(args)}"
    ]


def test_kubectl_waits_out_its_own_timeout(stubs, monkeypatch):
    # A namespace deletion that takes 200 s of its 5m: one attempt, not stopped.
    monkeypatch.setenv("ADVANCE", "200")

    result = run_retry(
        "delete",
        "namespace",
        "dgdr",
        "--ignore-not-found",
        "--wait=true",
        "--timeout=5m",
    )

    assert result.returncode == 0, result.stderr
    assert len(kubectl_calls(stubs)) == 1
    assert marker_lines(result.stderr) == []


def test_kubectl_rejects_a_timeout_it_cannot_read(stubs):
    result = run_retry("wait", "--for=delete", "pod/x", "--timeout", "1.5m")

    assert result.returncode == 2
    assert not (stubs / "calls.json").exists()


@pytest.mark.parametrize(
    "flag",
    [("-f", "-"), ("--filename", "-"), ("-f=-",), ("--filename=-",), ("-f-",)],
    ids=["short", "long", "short-equals", "long-equals", "short-attached"],
)
def test_stdin_manifest_is_sent_on_every_attempt(stubs, monkeypatch, flag):
    monkeypatch.setenv("FAIL_MATCH", "apply")
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv("ERROR", EOF_ON_APPLY)
    manifest = "kind: Secret\ndata: {HF_TOKEN: c2VjcmV0}\n"

    result = run_retry("apply", *flag, stdin=manifest)

    assert result.returncode == 0, result.stderr
    calls = kubectl_calls(stubs)
    assert [call["payload"] for call in calls] == [manifest, manifest]
    # The copy can hold a secret; the call removes it.
    assert calls[0]["manifest"] != "-"
    assert not Path(calls[0]["manifest"]).exists()


@pytest.mark.parametrize(
    "error",
    [HELM_EOF_THEN_REFUSED, HELM_OPENAPI_REFUSED],
    ids=["eof-then-refused", "openapi-refused"],
)
def test_helm_retries_transport_error(stubs, monkeypatch, error):
    monkeypatch.setenv("ERROR", error)
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv(
        "DEBUG_LINES",
        "E1209 17:31:50.411860     604 request.go:1255] Unexpected error when reading response body: "
        "unexpected EOF\nhelm.go:86: [debug] could not get server version from Kubernetes",
    )

    result = run_helm_retry(stubs, *HELM_ARGS)

    assert result.returncode == 0, result.stderr
    # Every call reads the release history once, before its first attempt.
    assert helm_commands(stubs) == ["history", "upgrade", "upgrade"]
    assert delays(stubs) == ["5"]
    assert marker_lines(result.stderr) == [
        f"{MARKER}helm attempt 2/6 starts after a transport error"
    ]
    assert result.stdout == "Release has been upgraded. Happy Helming!\n"


@pytest.mark.parametrize(
    "debug_lines,error",
    [
        # helm --wait gave up; a status poll had lost the tunnel meanwhile.
        (
            "wait.go:48: [debug] Error received when checking status of resource snapshot-agent. Error: "
            '\'Get "https://127.0.0.1:8443/apis/apps/v1/namespaces/default/daemonsets/snapshot-agent": '
            "dial tcp 127.0.0.1:8443: connect: connection refused'",
            "Error: INSTALLATION FAILED: context deadline exceeded",
        ),
        (
            "",
            "Error: UPGRADE FAILED: another operation (install/upgrade/rollback) is in progress",
        ),
        (
            "",
            'Error: INSTALLATION FAILED: namespaces "default" is forbidden: User "ci" cannot get resource '
            '"namespaces" in API group "" in the namespace "default"',
        ),
        (
            "",
            'Error: INSTALLATION FAILED: Internal error occurred: failed calling webhook "validate.nvidia.com": '
            'failed to call webhook: Post "https://dynamo-webhook.default.svc:443/validate?timeout=10s": dial '
            "tcp 10.0.12.7:443: connect: connection refused",
        ),
        ("", PERMANENT_ERRORS["helm-webhook-quotes-busy"]),
        ("", PERMANENT_ERRORS["helm-webhook-denied-reset"]),
    ],
    ids=[
        "wait-timeout",
        "pending-operation",
        "forbidden",
        "webhook-refused",
        "webhook-quotes-busy",
        "webhook-denied-reset",
    ],
)
def test_helm_does_not_retry_non_transport_errors(
    stubs, monkeypatch, debug_lines, error
):
    monkeypatch.setenv("DEBUG_LINES", debug_lines)
    monkeypatch.setenv("ERROR", error)
    monkeypatch.setenv("FAILURES", "10")

    result = run_helm_retry(stubs, *HELM_ARGS)

    assert result.returncode == 1
    assert helm_commands(stubs) == ["history", "upgrade"]
    assert delays(stubs) == []
    assert marker_lines(result.stderr) == []


@pytest.mark.parametrize("form", CALL_FORMS)
def test_helm_stops_after_six_attempts(stubs, monkeypatch, form):
    monkeypatch.setenv("ERROR", HELM_EOF_THEN_REFUSED)
    monkeypatch.setenv("FAILURES", "10")

    result = run_helm_retry(stubs, *HELM_ARGS, form=form)

    assert result.returncode == 1
    assert helm_commands(stubs) == ["history"] + ["upgrade"] * 6
    assert delays(stubs) == ["5", "10", "15", "20", "30"]
    assert len(marker_lines(result.stderr)) == 5


@pytest.mark.parametrize(
    "extra,limit",
    [
        ((), "420s"),
        (("--wait", "--timeout", "10m"), "720s"),
        (("--timeout=15m",), "1020s"),
        (("--timeout", "1m30s"), "210s"),
    ],
    ids=["helm-default", "ten-minutes", "equals-form", "minutes-and-seconds"],
)
def test_helm_attempt_limit_follows_helm_timeout(stubs, extra, limit):
    result = run_helm_retry(stubs, *HELM_ARGS, *extra)

    assert result.returncode == 0, result.stderr
    # The history read before the first attempt has its own 60 s limit.
    assert timeouts(stubs) == [
        "--kill-after=5s 60s helm history dynamo-platform --namespace default --output json",
        f"--kill-after=5s {limit} helm upgrade --install dynamo-platform . {' '.join(extra)}".rstrip(),
    ]


def test_helm_rejects_a_timeout_it_cannot_read(stubs):
    result = run_helm_retry(stubs, *HELM_ARGS, "--timeout", "1.5m")

    assert result.returncode == 2
    assert not (stubs / "helm.json").exists()


@pytest.mark.parametrize("form", CALL_FORMS)
@pytest.mark.parametrize(
    "revisions,pending,cleanup",
    [
        (
            [],
            "pending-install",
            ["uninstall", "dynamo-platform", "--namespace", "default"],
        ),
        (
            [{"revision": 1, "status": "deployed"}],
            "pending-upgrade",
            ["rollback", "dynamo-platform", "1", "--namespace", "default"],
        ),
        (
            [
                {"revision": 1, "status": "superseded"},
                {"revision": 2, "status": "deployed"},
            ],
            "pending-rollback",
            ["rollback", "dynamo-platform", "2", "--namespace", "default"],
        ),
    ],
    ids=["pending-install", "pending-upgrade", "pending-rollback"],
)
def test_helm_cleans_own_pending_revision_before_retry(
    stubs, monkeypatch, form, revisions, pending, cleanup
):
    monkeypatch.setenv("REVISIONS", json.dumps(revisions))
    monkeypatch.setenv("LEAVE_PENDING", pending)
    monkeypatch.setenv("ERROR", HELM_EOF_THEN_REFUSED)
    monkeypatch.setenv("FAILURES", "1")

    result = run_helm_retry(stubs, "--reset-pending=true", *HELM_ARGS, form=form)

    assert result.returncode == 0, result.stderr
    calls = helm_calls(stubs)
    assert [call["args"][0] for call in calls] == [
        "history",
        "upgrade",
        "history",
        cleanup[0],
        "upgrade",
    ]
    assert calls[3]["args"] == cleanup
    # The cleanup reaches the same cluster as the command.
    assert {call["kubeconfig"] for call in calls} == {
        str(stubs / "kubeconfig-vcluster")
    }
    assert len(marker_lines(result.stderr)) == 1
    # Each release read and cleanup has its own limit.
    assert [line for line in timeouts(stubs) if "upgrade" not in line] == [
        "--kill-after=5s 60s helm history dynamo-platform --namespace default --output json"
    ] * 2 + [f"--kill-after=5s 60s helm {' '.join(cleanup)}"]


def test_helm_leaves_pending_revision_it_did_not_create(stubs, monkeypatch):
    # Another job's install is in flight before this call starts.
    monkeypatch.setenv(
        "REVISIONS", json.dumps([{"revision": 1, "status": "pending-install"}])
    )
    monkeypatch.setenv("ERROR", HELM_EOF_THEN_REFUSED)
    monkeypatch.setenv("FAILURES", "1")

    result = run_helm_retry(stubs, "--reset-pending=true", *HELM_ARGS)

    assert result.returncode == 1
    assert helm_commands(stubs) == ["history", "upgrade", "upgrade"]
    assert "already pending-install" in result.stderr
    assert (
        "another operation (install/upgrade/rollback) is in progress" in result.stderr
    )
    assert OWN_PENDING not in result.stderr


@pytest.mark.parametrize(
    "flag",
    [None, "--reset-pending=false", "--reset-pending="],
    ids=["absent", "false", "empty"],
)
def test_helm_reports_pending_revision_it_may_have_left(stubs, monkeypatch, flag):
    # The first attempt lost the answer to its release write.
    monkeypatch.setenv("LEAVE_PENDING", "pending-install")
    monkeypatch.setenv("ERROR", HELM_RELEASE_WRITE_EOF)
    monkeypatch.setenv("FAILURES", "1")
    args = HELM_ARGS if flag is None else (flag, *HELM_ARGS)

    result = run_helm_retry(stubs, *args)

    assert result.returncode == 1
    # A non-owner leaves the revision alone and says it may be its own.
    assert helm_commands(stubs) == ["history", "upgrade", "upgrade"]
    assert (
        f"{OWN_PENDING}: a retry met it after a transport error"
        in result.stderr.splitlines()
    )


def test_helm_attempt_killed_before_its_limit_may_have_left_the_pending_revision(
    stubs, monkeypatch
):
    # The first attempt dies of SIGKILL after it wrote the release record.
    monkeypatch.setenv("LEAVE_PENDING", "pending-install")
    monkeypatch.setenv("KILLED", "1")
    monkeypatch.setenv("FAILURES", "1")

    result = run_helm_retry(stubs, *HELM_ARGS)

    assert result.returncode == 1
    assert helm_commands(stubs) == ["history", "upgrade", "upgrade"]
    assert (
        "helm attempt 1/6 was killed by a signal before its 420s limit; waiting 5s"
        in result.stderr
    )
    assert (
        f"{OWN_PENDING}: a retry met it after an attempt killed by a signal before its "
        "time limit" in result.stderr.splitlines()
    )


# H1: another job's install was pending before the call, and the first attempt
# failed before it could reach the release: at the reachability check, or
# stopped at its limit without an error.
@pytest.mark.parametrize(
    "error,advance",
    [
        (HELM_UNREACHABLE_EOF, None),
        (
            "wait.go:48: [debug] beginning wait for 2 resources with timeout of 30s",
            "200",
        ),
    ],
    ids=["unreachable", "stopped-at-limit"],
)
def test_helm_h1_pending_install_from_before_the_call_is_not_own(
    stubs, monkeypatch, error, advance
):
    monkeypatch.setenv(
        "REVISIONS", json.dumps([{"revision": 1, "status": "pending-install"}])
    )
    monkeypatch.setenv("ERROR", error)
    monkeypatch.setenv("FAILURES", "1")
    if advance:
        monkeypatch.setenv("UPGRADE_ADVANCE", advance)

    result = run_helm_retry(stubs, *HELM_ARGS, "--timeout", "30s")

    assert result.returncode == 1
    assert OWN_PENDING not in result.stderr
    # The non-owner read the history before its first attempt, and the retry
    # met the same pending revision.
    assert helm_commands(stubs) == ["history", "upgrade", "upgrade"]
    assert len(marker_lines(result.stderr)) == 1
    assert (
        "another operation (install/upgrade/rollback) is in progress" in result.stderr
    )


# H1b: no release before the call; another job's install created the pending
# revision while this call waited after a failure at the reachability check.
def test_helm_h1b_pending_install_created_during_the_call_is_not_own(
    stubs, monkeypatch
):
    monkeypatch.setenv("ERROR", HELM_UNREACHABLE_EOF)
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv("LEAVE_PENDING", "pending-install")

    result = run_helm_retry(stubs, *HELM_ARGS)

    assert result.returncode == 1
    assert OWN_PENDING not in result.stderr
    assert helm_commands(stubs) == ["history", "upgrade", "upgrade"]
    assert helm_state(stubs)["revisions"] == [
        {"revision": 1, "status": "pending-install"}
    ]


# The tunnel is down when the call starts, so the history read fails too: with
# no baseline, a pending revision that the retry meets counts as another job's.
@pytest.mark.parametrize(
    "error,advance",
    [
        (HELM_UNREACHABLE_EOF, None),
        (
            "wait.go:48: [debug] beginning wait for 2 resources with timeout of 30s",
            "200",
        ),
    ],
    ids=["unreachable", "stopped-at-limit"],
)
def test_helm_pending_revision_after_an_unreadable_history_is_not_own(
    stubs, monkeypatch, error, advance
):
    monkeypatch.setenv("HISTORY_ERROR", HELM_UNREACHABLE_EOF)
    monkeypatch.setenv("ERROR", error)
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv("LEAVE_PENDING", "pending-install")
    if advance:
        monkeypatch.setenv("UPGRADE_ADVANCE", advance)

    result = run_helm_retry(stubs, *HELM_ARGS, "--timeout", "30s")

    assert result.returncode == 1
    assert OWN_PENDING not in result.stderr
    assert "Cannot read the history of release dynamo-platform" in result.stderr
    assert helm_commands(stubs) == ["history", "upgrade", "upgrade"]
    assert (
        "another operation (install/upgrade/rollback) is in progress" in result.stderr
    )


# A new pending revision counts as this call's only after a retried attempt
# that may have got past the release write. helm 3 runs these steps before
# that write: the reachability check, the release history read, the install
# of crds/ files, the server version and API group reads, template rendering,
# the manifest builds and checks, and the check for existing resources.
# The pre-install hooks and the resource creates come after it.
@pytest.mark.parametrize(
    "error,own",
    [
        (HELM_UNREACHABLE_EOF, False),
        (
            'Error: UPGRADE FAILED: Kubernetes cluster unreachable: Get "https://127.0.0.1:8443/version": '
            "dial tcp 127.0.0.1:8443: connect: connection refused",
            False,
        ),
        (HELM_HISTORY_QUERY_REFUSED, False),
        (HELM_CRD_INSTALL_EOF, False),
        (HELM_EOF_THEN_REFUSED, False),
        (HELM_API_VERSIONS_REFUSED, False),
        (HELM_TEMPLATE_LOOKUP_EOF, False),
        (HELM_OPENAPI_REFUSED, False),
        (
            'Error: UPGRADE FAILED: error validating "": error validating data: failed to download '
            'openapi: Get "https://127.0.0.1:8443/openapi/v2?timeout=32s": dial tcp 127.0.0.1:8443: '
            "connect: connection refused",
            False,
        ),
        (HELM_CREATE_NAMESPACE_OPENAPI_REFUSED, False),
        (HELM_RESOURCE_CHECK_REFUSED, False),
        (HELM_RELEASE_WRITE_EOF, True),
        (HELM_HOOK_OPENAPI_REFUSED, True),
        (TRANSIENT_ERRORS["helm-hook-refused"], True),
        (
            "Error: 38 errors occurred:\n"
            '\t* Post "https://127.0.0.1:8443/apis/rbac.authorization.k8s.io/v1/clusterroles'
            '?fieldManager=helm": unexpected EOF',
            True,
        ),
        (TRANSIENT_ERRORS["record-release-eof"], True),
    ],
    ids=[
        "unreachable",
        "upgrade-unreachable",
        "history-query",
        "crd-install",
        "server-version",
        "api-versions",
        "template-lookup",
        "release-manifest-openapi",
        "upgrade-manifest-openapi",
        "create-namespace-openapi",
        "resource-check",
        "release-write",
        "hook-openapi",
        "hook-create",
        "resource-create",
        "record-release",
    ],
)
def test_helm_own_pending_needs_an_attempt_past_the_release_write(
    stubs, monkeypatch, error, own
):
    monkeypatch.setenv("ERROR", error)
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv("LEAVE_PENDING", "pending-install")

    result = run_helm_retry(stubs, *HELM_ARGS)

    assert result.returncode == 1
    assert (OWN_PENDING in result.stderr) == own
    assert helm_commands(stubs) == ["history", "upgrade", "upgrade"]


def test_helm_unreadable_history_disables_cleanup(stubs, monkeypatch):
    monkeypatch.setenv(
        "HISTORY_ERROR",
        'Error: Kubernetes cluster unreachable: Get "https://127.0.0.1:8443/version": dial tcp '
        "127.0.0.1:8443: connect: connection refused",
    )
    monkeypatch.setenv("ERROR", HELM_EOF_THEN_REFUSED)
    monkeypatch.setenv("FAILURES", "1")

    result = run_helm_retry(stubs, "--reset-pending=true", *HELM_ARGS)

    assert result.returncode == 0, result.stderr
    assert helm_commands(stubs) == ["history", "upgrade", "upgrade"]


def test_helm_failing_cleanup_reports_attempts_that_did_not_run(stubs, monkeypatch):
    monkeypatch.setenv("REVISIONS", json.dumps([{"revision": 1, "status": "deployed"}]))
    monkeypatch.setenv("LEAVE_PENDING", "pending-upgrade")
    monkeypatch.setenv("ROLLBACK_ERROR", "Error: rollback refused")
    monkeypatch.setenv("ERROR", HELM_EOF_THEN_REFUSED)
    monkeypatch.setenv("FAILURES", "1")

    result = run_helm_retry(stubs, "--reset-pending=true", *HELM_ARGS)

    assert result.returncode == 1
    # The pending revision is never cleaned, so no second upgrade runs.
    assert helm_commands(stubs) == ["history", "upgrade"] + ["history", "rollback"] * 5
    assert delays(stubs) == ["5", "10", "15", "20", "30"]
    # No retry ran, so no line counts one.
    assert marker_lines(result.stderr) == []
    for attempt, delay in [(2, 10), (3, 15), (4, 20), (5, 30)]:
        assert (
            f"helm attempt {attempt}/6 did not run: reading or cleaning the release before it "
            f"failed; waiting {delay}s" in result.stderr
        )
    assert "helm attempt 6/6 did not run" in result.stderr


def test_helm_release_check_that_ends_past_the_window_stops_the_retries(
    stubs, monkeypatch
):
    # The first attempt fails at 194 s, and its 5 s wait ends at 201 s.
    monkeypatch.setenv("REVISIONS", json.dumps([{"revision": 1, "status": "deployed"}]))
    monkeypatch.setenv("LEAVE_PENDING", "pending-upgrade")
    monkeypatch.setenv("ERROR", HELM_RELEASE_WRITE_EOF)
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv("UPGRADE_ADVANCE", "194")
    monkeypatch.setenv("OVERSLEEP", "2")

    result = run_helm_retry(stubs, "--reset-pending=true", *HELM_ARGS)

    assert result.returncode == 1
    # The release check still cleans the revision; no second attempt runs.
    assert helm_commands(stubs) == ["history", "upgrade", "history", "rollback"]
    assert marker_lines(result.stderr) == []
    assert (
        "helm: not retrying: the release check before attempt 2 ended after the 200s "
        "retry window" in result.stderr
    )


def test_helm_owner_finishes_an_uninstall_from_before_the_call(stubs, monkeypatch):
    # An earlier job's uninstall lost the tunnel: helm refuses to upgrade it.
    monkeypatch.setenv(
        "REVISIONS", json.dumps([{"revision": 1, "status": "uninstalling"}])
    )

    result = run_helm_retry(stubs, "--reset-pending=true", *HELM_ARGS)

    assert result.returncode == 0, result.stderr
    assert helm_commands(stubs) == ["history", "history", "uninstall", "upgrade"]
    assert helm_state(stubs)["revisions"] == [{"revision": 1, "status": "deployed"}]


def test_helm_owner_repeats_its_own_interrupted_uninstall(stubs, monkeypatch):
    monkeypatch.setenv("LEAVE_PENDING", "pending-install")
    monkeypatch.setenv("ERROR", HELM_EOF_THEN_REFUSED)
    monkeypatch.setenv("FAILURES", "1")
    # The cleanup's own uninstall loses the tunnel too.
    monkeypatch.setenv("UNINSTALL_FAILURES", "1")

    result = run_helm_retry(stubs, "--reset-pending=true", *HELM_ARGS)

    assert result.returncode == 0, result.stderr
    assert helm_commands(stubs) == [
        "history",
        "upgrade",
        "history",
        "uninstall",
        "history",
        "uninstall",
        "upgrade",
    ]
    assert "helm attempt 2/6 did not run" in result.stderr
    assert marker_lines(result.stderr) == [
        f"{MARKER}helm attempt 3/6 starts after a transport error"
    ]
    assert helm_state(stubs)["revisions"] == [{"revision": 1, "status": "deployed"}]


# An earlier uninstall left revision 4 uninstalling. Revision 3 is still
# deployed when 4 was a failed upgrade.
@pytest.mark.parametrize(
    "older", ["superseded", "deployed"], ids=["none-deployed", "older-deployed"]
)
def test_helm_owner_cleans_its_pending_install_after_a_purge_that_failed(
    stubs, monkeypatch, older
):
    # The uninstall before attempt 1 purges revisions 3 and 4 and still fails.
    monkeypatch.setenv(
        "REVISIONS",
        json.dumps(
            [
                {"revision": 3, "status": older},
                {"revision": 4, "status": "uninstalling"},
            ]
        ),
    )
    monkeypatch.setenv("UNINSTALL_FAILURES", "1")
    monkeypatch.setenv("UNINSTALL_PURGED_ERROR", HELM_UNINSTALL_PURGE_EOF)
    # Attempt 2 then leaves revision 1 pending-install.
    monkeypatch.setenv("LEAVE_PENDING", "pending-install")
    monkeypatch.setenv("ERROR", HELM_RELEASE_WRITE_EOF)
    monkeypatch.setenv("FAILURES", "1")

    result = run_helm_retry(stubs, "--reset-pending=true", *HELM_ARGS)

    assert result.returncode == 0, result.stderr
    assert helm_commands(stubs) == [
        "history",
        "history",
        "uninstall",
        "history",
        "upgrade",
        "history",
        "uninstall",
        "upgrade",
    ]
    assert (
        "Release dynamo-platform revision 1 is pending-install, and no revision from before "
        "this call remains; uninstalling it" in result.stderr
    )
    assert helm_state(stubs)["revisions"] == [{"revision": 1, "status": "deployed"}]


def test_helm_owner_keeps_older_revisions_after_a_failed_history_read(
    stubs, monkeypatch
):
    # Attempt 1 leaves revision 2 pending-upgrade, and the release check before
    # attempt 2 fails to read the history once. Revision 1 still counts as
    # older than the call, so the owner rolls back instead of uninstalling.
    monkeypatch.setenv("REVISIONS", json.dumps([{"revision": 1, "status": "deployed"}]))
    monkeypatch.setenv("SUPERSEDE_ON_FAIL", "1")
    monkeypatch.setenv("LEAVE_PENDING", "pending-upgrade")
    monkeypatch.setenv("ERROR", HELM_RELEASE_WRITE_EOF)
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv("HISTORY_FAIL_AT", "2")
    monkeypatch.setenv("HISTORY_FAIL_ERROR", HELM_UNREACHABLE_EOF)

    result = run_helm_retry(stubs, "--reset-pending=true", *HELM_ARGS)

    assert result.returncode == 0, result.stderr
    assert helm_commands(stubs) == [
        "history",
        "upgrade",
        "history",
        "history",
        "rollback",
        "upgrade",
    ]


@pytest.mark.parametrize(
    "revisions,target",
    [
        # The upgrade marked revision 1 superseded, then lost the tunnel
        # before it recorded revision 2.
        ([{"revision": 1, "status": "deployed"}], "1"),
        # No revision was ever deployed, but the release existed.
        (
            [
                {"revision": 1, "status": "superseded"},
                {"revision": 2, "status": "failed"},
            ],
            "2",
        ),
        # The revision deployed at the start, not the newer failed one.
        (
            [
                {"revision": 1, "status": "superseded"},
                {"revision": 2, "status": "deployed"},
                {"revision": 3, "status": "failed"},
            ],
            "2",
        ),
    ],
    ids=["deployed-then-superseded", "never-deployed", "deployed-before-a-failure"],
)
def test_helm_owner_rolls_back_a_release_that_existed(
    stubs, monkeypatch, revisions, target
):
    monkeypatch.setenv("REVISIONS", json.dumps(revisions))
    monkeypatch.setenv("SUPERSEDE_ON_FAIL", "1")
    monkeypatch.setenv("LEAVE_PENDING", "pending-upgrade")
    monkeypatch.setenv("ERROR", HELM_EOF_THEN_REFUSED)
    monkeypatch.setenv("FAILURES", "1")

    result = run_helm_retry(stubs, "--reset-pending=true", *HELM_ARGS)

    assert result.returncode == 0, result.stderr
    calls = helm_calls(stubs)
    assert [call["args"][0] for call in calls] == [
        "history",
        "upgrade",
        "history",
        "rollback",
        "upgrade",
    ]
    assert calls[3]["args"] == [
        "rollback",
        "dynamo-platform",
        target,
        "--namespace",
        "default",
    ]


@pytest.mark.parametrize(
    "args",
    [
        ("dynamo-platform", "default", "upgrade", "--install", "dynamo-platform", "."),
        HELM_ARGS + ("--kubeconfig", "/tmp/host"),
        HELM_ARGS + ("--kube-context=host",),
    ],
    ids=["missing-separator", "kubeconfig-flag", "kube-context-flag"],
)
def test_helm_rejects_bad_usage(stubs, args):
    result = run_helm_retry(stubs, *args)

    assert result.returncode == 2
    assert not (stubs / "helm.json").exists()


def load_step(action, name):
    data = yaml.safe_load((ACTIONS / action / "action.yml").read_text())
    return next(step for step in data["runs"]["steps"] if step.get("name") == name)


def render(text, context):
    # Fails with KeyError on an expression the test did not expect.
    return re.sub(r"\$\{\{\s*(.+?)\s*\}\}", lambda m: context[m.group(1)], text)


def prepare_action_step(tmp_path, action, name, context):
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    context = {
        "github.workspace": str(workspace),
        "github.action_path": str(ACTIONS / action),
        "github.run_id": "1",
        **context,
    }
    step = load_step(action, name)
    env = shell_environment()
    env.update(
        {key: render(str(value), context) for key, value in step.get("env", {}).items()}
    )
    for variable in ("GITHUB_OUTPUT", "GITHUB_ENV", "GITHUB_STEP_SUMMARY"):
        env[variable] = str(tmp_path / variable.lower())
    env["GITHUB_WORKSPACE"] = str(workspace)
    script = tmp_path / "step.sh"
    script.write_text(render(step["run"], context))
    # The command line GitHub uses for `shell: bash`.
    return (
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", str(script)],
        workspace,
        env,
    )


def run_action_step(tmp_path, action, name, context):
    command, workspace, env = prepare_action_step(tmp_path, action, name, context)
    return subprocess.run(
        command, capture_output=True, text=True, timeout=8, cwd=workspace, env=env
    )


def apply_args(tmp_path):
    return [call["args"] for call in kubectl_calls(tmp_path) if "apply" in call["args"]]


def test_model_cache_step_survives_tunnel_drop(stubs, monkeypatch):
    # The PV applied, then the tunnel dropped before the PVC (deploy-operator job).
    monkeypatch.setenv("FAIL_MATCH", "apply")
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv("ERROR", EOF_ON_APPLY)
    monkeypatch.setenv(
        "FAIL_STDOUT", "persistentvolume/model-cache serverside-applied\n"
    )

    result = run_action_step(
        stubs,
        "setup-dynamo-operator",
        "Create shared model cache PV/PVC",
        {
            "inputs.model_cache_server": "cache.example",
            "inputs.model_cache_path": "/models",
            "inputs.model_cache_pvc": "model-cache",
        },
    )

    assert result.returncode == 0, result.stdout + result.stderr
    calls = kubectl_calls(stubs)
    assert len(calls) == 2
    assert calls[0]["payload"] == calls[1]["payload"]
    assert "kind: PersistentVolume\n" in calls[0]["payload"]
    assert "kind: PersistentVolumeClaim\n" in calls[0]["payload"]
    assert "server: cache.example\n" in calls[0]["payload"]
    assert len(marker_lines(result.stderr)) == 1
    # The step wrote the manifest, so kubectl skips its OpenAPI download.
    assert all("--validate=false" in args for args in apply_args(stubs))


def test_hf_secret_step_survives_tunnel_drop_and_removes_manifest(stubs, monkeypatch):
    monkeypatch.setenv("FAIL_MATCH", "apply")
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv("ERROR", EOF_ON_APPLY)
    monkeypatch.setenv(
        "RESPONSES",
        json.dumps([["--dry-run=client", "kind: Secret\ndata: {HF_TOKEN: c2VjcmV0}"]]),
    )

    result = run_action_step(
        stubs,
        "setup-dynamo-operator",
        "Create HF token secret",
        {"inputs.hf_token": "secret"},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    applies = [call for call in kubectl_calls(stubs) if "apply" in call["args"]]
    assert len(applies) == 2
    assert (
        applies[0]["payload"]
        == applies[1]["payload"]
        == "kind: Secret\ndata: {HF_TOKEN: c2VjcmV0}\n"
    )
    # The file held the token; the step removes it on exit.
    assert not Path(applies[0]["manifest"]).exists()
    assert all("--validate=false" in call["args"] for call in applies)


def test_host_namespace_step_survives_api_timeout(stubs, monkeypatch):
    # The host API timed out reading OpenAPI (SGLang Snapshot Operator Setup job).
    monkeypatch.setenv("FAIL_MATCH", "apply")
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv("ERROR", OPENAPI_CLIENT_TIMEOUT)
    monkeypatch.setenv(
        "RESPONSES",
        json.dumps(
            [["--dry-run=client", "kind: Namespace\nmetadata: {name: gh-id-1}"]]
        ),
    )

    result = run_action_step(
        stubs,
        "setup-dynamo-operator",
        "Create host namespace",
        {
            "steps.resolve-names.outputs.namespace": "gh-id-1-pr-1-dt",
            "steps.resolve-names.outputs.namespace_suffix": "pr-1",
        },
    )

    assert result.returncode == 0, result.stdout + result.stderr
    commands = [call["args"] for call in kubectl_calls(stubs)]
    applies = [call for call in kubectl_calls(stubs) if "apply" in call["args"]]
    assert len(applies) == 2
    assert (
        applies[0]["payload"]
        == applies[1]["payload"]
        == "kind: Namespace\nmetadata: {name: gh-id-1}\n"
    )
    assert any("label" in args for args in commands)
    assert all("--validate=false" in call["args"] for call in applies)


def test_snapshot_crd_step_skips_the_openapi_download(stubs):
    result = run_action_step(
        stubs, "setup-dynamo-operator", "Install snapshot CRDs for checkpoint", {}
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert helm_calls(stubs)[0]["args"][:2] == ["show", "crds"]
    (applied,) = apply_args(stubs)
    assert "--validate=false" in applied


def test_snapshot_agent_step_survives_tunnel_drop(stubs, monkeypatch):
    # helm lost the tunnel while reading the server version (vLLM Snapshot Agent Setup job).
    monkeypatch.setenv("ERROR", HELM_EOF_THEN_REFUSED)
    monkeypatch.setenv("FAILURES", "1")
    # Only helm fails here: no kubectl call carries this argument.
    monkeypatch.setenv("FAIL_MATCH", "--no-such-argument")
    monkeypatch.setenv(
        "RESPONSES",
        json.dumps(
            [
                ["get deployment -n", "snapshot-operator"],
                ["get daemonset -n", "snapshot-agent"],
                ['@.name=="agent"', "500m"],
                ['@.name=="pagebroker"', "1"],
                ["accessModes", "ReadWriteMany"],
                ["desiredNumberScheduled", "2"],
            ]
        ),
    )

    result = run_action_step(
        stubs,
        "setup-snapshot-agent",
        "Install snapshot-agent",
        {
            "inputs.namespace": "default",
            "inputs.release_name": "snapshot",
            "inputs.chart_version": "0.2.0",
            "inputs.storage_size": "64Gi",
            "inputs.storage_class": "azurefile-csi",
            "inputs.storage_pvc_name": "snapshot-pvc",
        },
    )

    assert result.returncode == 0, result.stdout + result.stderr
    upgrades = [
        call["args"] for call in helm_calls(stubs) if call["args"][0] == "upgrade"
    ]
    assert len(upgrades) == 2
    assert upgrades[0] == upgrades[1]
    # helm skips the release manifest's OpenAPI download through the tunnel.
    assert "--disable-openapi-validation" in upgrades[0]
    assert len(marker_lines(result.stderr)) == 1


HPM_DAEMONSET = "daemonset/vcluster-hpm-hostpath-mapper"
# kubectl 1.36 on a DaemonSet that does not exist, as a real API server answered.
HPM_DAEMONSET_NOT_FOUND = 'Error from server (NotFound): daemonsets.apps "vcluster-hpm-hostpath-mapper" not found'
HPM_DAEMONSET_FORBIDDEN = (
    'Error from server (Forbidden): daemonsets.apps "vcluster-hpm-hostpath-mapper" '
    'is forbidden: User "ci" cannot get resource "daemonsets" in API group "apps" '
    'in the namespace "gh-id-1-checkpoint-vllm-dt"'
)
HPM_ADOPTING = "vcluster-hpm was installed concurrently; adopting it"
HPM_OWN_PENDING = (
    "::warning::The pending vcluster-hpm revision may be this job's own; the step "
    "passes only if the DaemonSet already exists and rolls out"
)
HPM_ONLY_WRITER = (
    "::warning::This job is the only writer of vcluster-hpm, so no other job "
    "finishes its pending revision; the step passes only if the DaemonSet already "
    "exists and rolls out"
)
HPM_NO_DAEMONSET = (
    "::error::No vcluster-hpm DaemonSet appeared within 300s; the job that left "
    "the pending revision may have stopped"
)


def run_hostpath_mapper_step(tmp_path, namespace, reset_existing):
    return run_action_step(
        tmp_path,
        "setup-dynamo-operator",
        "Install vCluster HostPath Mapper",
        {
            "steps.resolve-names.outputs.vcluster_name": "ci-1-checkpoint-vllm",
            "steps.resolve-names.outputs.namespace": namespace,
            "inputs.reset_existing": reset_existing,
        },
    )


def daemonset_calls(tmp_path, command):
    # The kubectl calls with command ("get" or "rollout") on the HPM DaemonSet.
    return [
        call["args"]
        for call in kubectl_calls(tmp_path)
        if HPM_DAEMONSET in call["args"] and command in call["args"]
    ]


@pytest.mark.parametrize(
    "namespace,reset_existing,expected",
    [
        (
            "gh-id-1-checkpoint-vllm-dt",
            "true",
            ["history", "upgrade", "history", "uninstall", "upgrade"],
        ),
        # Another run may own the pending revision in the shared namespace.
        ("dynamo-deploy-test", "true", ["history", "upgrade", "upgrade"]),
        ("gh-id-1-checkpoint-vllm-dt", "false", ["history", "upgrade", "upgrade"]),
    ],
    ids=["owner", "shared-namespace", "not-owner"],
)
def test_hostpath_mapper_cleans_pending_release_only_as_owner(
    stubs, monkeypatch, namespace, reset_existing, expected
):
    # The first attempt fails before the release write and a pending revision
    # appears. Only the owner may remove it; any other caller treats it as
    # another job's install, which creates its DaemonSet at 20 s on the fake
    # clock.
    owner = "uninstall" in expected
    monkeypatch.setenv("LEAVE_PENDING", "pending-install")
    monkeypatch.setenv("ERROR", HELM_EOF_THEN_REFUSED)
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv("FAIL_MATCH", "--no-such-argument")
    if not owner:
        monkeypatch.setenv(
            "ABSENT", json.dumps([[HPM_DAEMONSET, HPM_DAEMONSET_NOT_FOUND, 20]])
        )

    result = run_hostpath_mapper_step(stubs, namespace, reset_existing)

    assert result.returncode == 0, result.stdout + result.stderr
    assert helm_commands(stubs) == expected
    # The owner removes the pending revision and installs the chart itself.
    # Any other caller adopts the concurrent install: it waits for the
    # DaemonSet to appear, then for its rollout.
    assert (HPM_ADOPTING in result.stdout) == (not owner)
    polls = daemonset_calls(stubs, "get")
    if owner:
        assert polls == []
    else:
        assert len(polls) >= 2
        assert clock(stubs) >= 20
    assert len(daemonset_calls(stubs, "rollout")) == 1
    # The chart goes to the host cluster, and this step keeps helm's OpenAPI
    # download.
    assert "--disable-openapi-validation" not in helm_calls(stubs)[-1]["args"]
    # The step has a hard limit, and the helm attempt its own.
    assert (
        timeouts(stubs)[0]
        == "--verbose --kill-after=10s 27m bash -euo pipefail /dev/fd/3"
    )
    assert any(
        line.startswith("--kill-after=5s 720s helm upgrade") for line in timeouts(stubs)
    )


@pytest.mark.parametrize(
    "namespace,reset_existing",
    [("dynamo-deploy-test", "true"), ("gh-id-1-checkpoint-vllm-dt", "false")],
    ids=["shared-namespace", "not-owner"],
)
@pytest.mark.parametrize("daemonset", ["missing", "present"])
def test_hostpath_mapper_does_not_wait_for_its_own_pending_revision(
    stubs, monkeypatch, namespace, reset_existing, daemonset
):
    # This job's first attempt wrote its revision and lost the answer before
    # it created any workload, so the retry meets its own pending revision.
    if daemonset == "present":
        # An earlier install deployed revision 1 and its DaemonSet.
        monkeypatch.setenv(
            "REVISIONS", json.dumps([{"revision": 1, "status": "deployed"}])
        )
        monkeypatch.setenv("LEAVE_PENDING", "pending-upgrade")
        monkeypatch.setenv(
            "ERROR",
            HELM_RELEASE_WRITE_EOF.replace("Error: ", "Error: UPGRADE FAILED: ", 1),
        )
    else:
        monkeypatch.setenv("LEAVE_PENDING", "pending-install")
        monkeypatch.setenv("ERROR", HELM_RELEASE_WRITE_EOF)
        monkeypatch.setenv(
            "ABSENT", json.dumps([[HPM_DAEMONSET, HPM_DAEMONSET_NOT_FOUND, None]])
        )
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv("FAIL_MATCH", "--no-such-argument")

    result = run_hostpath_mapper_step(stubs, namespace, reset_existing)

    assert (result.returncode == 0) == (daemonset == "present"), (
        result.stdout + result.stderr
    )
    assert helm_commands(stubs) == ["history", "upgrade", "upgrade"]
    assert OWN_PENDING in result.stdout
    assert HPM_OWN_PENDING in result.stdout
    assert HPM_ADOPTING not in result.stdout
    # One rollout check of what exists, and no wait for a DaemonSet that
    # nobody may create: the only sleep is retry_helm's.
    assert daemonset_calls(stubs, "get") == []
    assert len(daemonset_calls(stubs, "rollout")) == 1
    assert len(delays(stubs)) == 1
    if daemonset == "missing":
        assert HPM_DAEMONSET_NOT_FOUND in result.stderr


@pytest.mark.parametrize("pending", ["before-the-call", "unreadable-history"])
def test_hostpath_mapper_owner_does_not_wait_for_a_daemonset_nobody_creates(
    stubs, monkeypatch, pending
):
    # The owner is the only writer of vcluster-hpm in its namespace. A pending
    # revision that it does not clean is one that an earlier attempt of this
    # run left, or one that its own attempt wrote after a failed history read.
    if pending == "before-the-call":
        monkeypatch.setenv(
            "REVISIONS", json.dumps([{"revision": 1, "status": "pending-install"}])
        )
    else:
        monkeypatch.setenv("HISTORY_FAIL_AT", "1")
        monkeypatch.setenv("HISTORY_FAIL_ERROR", HELM_UNREACHABLE_EOF)
        monkeypatch.setenv("LEAVE_PENDING", "pending-install")
        monkeypatch.setenv("ERROR", HELM_RELEASE_WRITE_EOF)
        monkeypatch.setenv("FAILURES", "1")
        monkeypatch.setenv("FAIL_MATCH", "--no-such-argument")
    monkeypatch.setenv(
        "ABSENT", json.dumps([[HPM_DAEMONSET, HPM_DAEMONSET_NOT_FOUND, None]])
    )

    result = run_hostpath_mapper_step(stubs, "gh-id-1-checkpoint-vllm-dt", "true")

    assert result.returncode == 1, result.stdout + result.stderr
    assert HPM_ONLY_WRITER in result.stdout
    assert HPM_ADOPTING not in result.stdout
    # One rollout check of what exists fails at once, with no wait for a
    # DaemonSet that nobody creates.
    assert daemonset_calls(stubs, "get") == []
    assert len(daemonset_calls(stubs, "rollout")) == 1
    assert HPM_DAEMONSET_NOT_FOUND in result.stderr
    assert clock(stubs) <= 5


def test_hostpath_mapper_stops_waiting_for_a_daemonset_nobody_creates(
    stubs, monkeypatch
):
    # Another job's install was pending before this step started, and its
    # DaemonSet never appears. Each lookup takes 25 s, as on a slow API.
    monkeypatch.setenv(
        "REVISIONS", json.dumps([{"revision": 1, "status": "pending-install"}])
    )
    monkeypatch.setenv(
        "ABSENT", json.dumps([[HPM_DAEMONSET, HPM_DAEMONSET_NOT_FOUND, None]])
    )
    monkeypatch.setenv("ADVANCE", "25")

    result = run_hostpath_mapper_step(stubs, "gh-id-1-checkpoint-vllm-dt", "false")

    assert result.returncode == 1, result.stdout + result.stderr
    assert HPM_ADOPTING in result.stdout
    assert HPM_NO_DAEMONSET in result.stdout
    assert daemonset_calls(stubs, "rollout") == []
    # The last lookup starts before the 300 s deadline.
    assert 300 <= clock(stubs) <= 300 + 25 + 5


def test_hostpath_mapper_stops_at_a_daemonset_lookup_that_fails_otherwise(
    stubs, monkeypatch
):
    # Another job's install was pending before this step started, and the
    # DaemonSet lookup gets an answer that no wait can change.
    monkeypatch.setenv(
        "REVISIONS", json.dumps([{"revision": 1, "status": "pending-install"}])
    )
    monkeypatch.setenv(
        "ABSENT", json.dumps([[HPM_DAEMONSET, HPM_DAEMONSET_FORBIDDEN, None]])
    )

    result = run_hostpath_mapper_step(stubs, "gh-id-1-checkpoint-vllm-dt", "false")

    assert result.returncode != 0, result.stdout + result.stderr
    assert HPM_ADOPTING in result.stdout
    assert HPM_DAEMONSET_FORBIDDEN in result.stderr
    assert HPM_NO_DAEMONSET not in result.stdout
    assert len(daemonset_calls(stubs, "get")) == 1
    assert daemonset_calls(stubs, "rollout") == []


@pytest.mark.parametrize(
    "step,context",
    [
        (
            "Create host namespace",
            {
                "steps.resolve-names.outputs.namespace": "gh-id-1-pr-1-dt",
                "steps.resolve-names.outputs.namespace_suffix": "pr-1",
            },
        ),
        (
            "Create shared model cache PV/PVC",
            {
                "inputs.model_cache_server": "cache.example",
                "inputs.model_cache_path": "/models",
                "inputs.model_cache_pvc": "model-cache",
            },
        ),
        ("Install snapshot CRDs for checkpoint", {}),
    ],
    ids=["host-namespace", "model-cache", "snapshot-crds"],
)
@pytest.mark.parametrize("outcome", ["applied", "apply-refused"])
def test_setup_steps_remove_their_manifest_files(
    stubs, monkeypatch, step, context, outcome
):
    if outcome == "apply-refused":
        monkeypatch.setenv("FAIL_MATCH", "apply")
        monkeypatch.setenv("FAILURES", "1")
        monkeypatch.setenv("ERROR", PERMANENT_ERRORS["forbidden"])

    result = run_action_step(stubs, "setup-dynamo-operator", step, context)

    assert (result.returncode == 0) == (outcome == "applied"), (
        result.stdout + result.stderr
    )
    (apply,) = [call for call in kubectl_calls(stubs) if "apply" in call["args"]]
    # mktemp wrote the manifest to TMPDIR; it is gone when the step ends, and
    # so is retry_kubectl's own directory.
    assert Path(apply["manifest"]).parent == stubs
    assert not list(stubs.glob("tmp.*"))
    assert not list(stubs.glob("ci-retry.*"))


def test_snapshot_crd_step_removes_its_manifest_when_helm_fails(stubs):
    write_executable(
        stubs / "bin" / "helm", "#!/bin/sh\necho 'Error: chart not found' >&2\nexit 1\n"
    )

    result = run_action_step(
        stubs, "setup-dynamo-operator", "Install snapshot CRDs for checkpoint", {}
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert not (stubs / "calls.json").exists()
    assert not list(stubs.glob("tmp.*"))


SNAPSHOT_AGENT_STEP = {
    "action": "setup-snapshot-agent",
    "step": "Install snapshot-agent",
    "context": {
        "inputs.namespace": "default",
        "inputs.release_name": "snapshot",
        "inputs.chart_version": "0.2.0",
        "inputs.storage_size": "64Gi",
        "inputs.storage_class": "azurefile-csi",
        "inputs.storage_pvc_name": "snapshot-pvc",
    },
    "responses": [
        ["get deployment -n", "snapshot-operator"],
        ["get daemonset -n", "snapshot-agent"],
        ['@.name=="agent"', "500m"],
        ['@.name=="pagebroker"', "1"],
        ["accessModes", "ReadWriteMany"],
        ["desiredNumberScheduled", "2"],
    ],
}
OPERATOR_STEP_CONTEXT = {
    "steps.resolve-names.outputs.vcluster_name": "ci-1",
    "steps.resolve-names.outputs.namespace": "gh-id-1-pr-1-dt",
}
DELETE_EXISTING_STEP = {
    "action": "setup-dynamo-operator",
    "step": "Delete existing vCluster for this run",
    "context": OPERATOR_STEP_CONTEXT,
    # A StatefulSet from an earlier attempt, whose pod is gone.
    "responses": [["get statefulset", "statefulset.apps/ci-1"], ["get pod -l", ""]],
    "stdout": "Deleting existing vCluster: ci-1",
}


def grove_webhook_configuration(name):
    rule = {
        "apiGroups": ["grove.io"],
        "apiVersions": ["v1alpha1"],
        "resources": ["podcliquesets"],
        "operations": ["CREATE"],
    }
    return json.dumps(
        {"webhooks": [{"name": name, "failurePolicy": "Fail", "rules": [rule]}]}
    )


VERIFY_OPERATOR_STEP = {
    "action": "setup-dynamo-operator",
    "step": "Verify operator image and admission webhooks",
    "responses": [
        ["--field-selector=status.phase=Running", "pod/dynamo-operator-1"],
        [
            "--dry-run=server",
            '{"metadata": {"annotations": '
            '{"nvidia.com/dynamo-operator-origin-version": "1.1.0"}}}',
        ],
        [
            "mutatingwebhookconfiguration/",
            grove_webhook_configuration("pcs.defaulting.webhooks.grove.io"),
        ],
        [
            "validatingwebhookconfiguration/",
            grove_webhook_configuration("pcs.validating.webhooks.grove.io"),
        ],
    ],
    "stdout": "Grove PodCliqueSet defaulting and validation webhooks are installed",
}
# The operator restart runs only after 120 s of unreachable webhooks, so these
# cases run the step up to its smoke tests and then the restart.
RESTART_OPERATOR_STEP = {
    **VERIFY_OPERATOR_STEP,
    "then": "restart_operator_for_webhook",
    "stdout": "Operator restarted and its replacement Pod is ready",
}

# Each kubectl read or wait that decides a setup step, as the step and a
# substring of that call's arguments.
WRAPPED_KUBECTL_CALLS = {
    "snapshot-agent-crds": {
        **SNAPSHOT_AGENT_STEP,
        "needle": "wait --for=condition=Established",
    },
    "snapshot-agent-operator-lookup": {
        **SNAPSHOT_AGENT_STEP,
        "needle": "app.kubernetes.io/component=operator",
    },
    "snapshot-agent-daemonset-lookup": {
        **SNAPSHOT_AGENT_STEP,
        "needle": "app.kubernetes.io/component=snapshot-agent",
    },
    "snapshot-agent-agent-cpu": {**SNAPSHOT_AGENT_STEP, "needle": '@.name=="agent"'},
    "snapshot-agent-pagebroker-cpu": {
        **SNAPSHOT_AGENT_STEP,
        "needle": '@.name=="pagebroker"',
    },
    "snapshot-agent-pvc-access-modes": {**SNAPSHOT_AGENT_STEP, "needle": "accessModes"},
    "snapshot-agent-desired-scheduled": {
        **SNAPSHOT_AGENT_STEP,
        "needle": "desiredNumberScheduled",
    },
    "snapshot-agent-operator-rollout": {
        **SNAPSHOT_AGENT_STEP,
        "needle": "rollout status deployment/",
    },
    "snapshot-agent-daemonset-rollout": {
        **SNAPSHOT_AGENT_STEP,
        "needle": "rollout status daemonset/",
    },
    "snapshot-agent-listing": {
        **SNAPSHOT_AGENT_STEP,
        "needle": "get deployment,daemonset,pods,pvc",
    },
    "delete-existing-statefulset": {
        **DELETE_EXISTING_STEP,
        "needle": "get statefulset",
    },
    "delete-existing-pod-wait": {**DELETE_EXISTING_STEP, "needle": "get pod -l"},
    "create-vcluster-host-version": {
        "action": "setup-dynamo-operator",
        "step": "Create vCluster",
        "context": {
            **OPERATOR_STEP_CONTEXT,
            "steps.resolve-vcluster-priority.outputs.priority_class": "",
            "inputs.reset_existing": "false",
            "inputs.checkpoint_enabled": "false",
            "inputs.model_cache_server": "",
            "inputs.model_cache_path": "",
        },
        "responses": [
            ["version --output=json", '{"serverVersion": {"gitVersion": "v1.36.4"}}']
        ],
        # Another job's release exists, so the step adopts it.
        "env": {"REVISIONS": json.dumps([{"revision": 1, "status": "deployed"}])},
        "needle": "version --output=json",
        "stdout": "pinning vCluster guest to v1.36.4",
    },
    "vcluster-pod-ready": {
        "action": "setup-dynamo-operator",
        "step": "Wait for vCluster pod to be ready",
        "context": OPERATOR_STEP_CONTEXT,
        "needle": "wait --for=condition=ready",
    },
    "hostpath-mapper-rollout": {
        "action": "setup-dynamo-operator",
        "step": "Install vCluster HostPath Mapper",
        "context": {**OPERATOR_STEP_CONTEXT, "inputs.reset_existing": "false"},
        "needle": "rollout status daemonset/",
    },
    "snapshot-crds-for-checkpoint": {
        "action": "setup-dynamo-operator",
        "step": "Install snapshot CRDs for checkpoint",
        "needle": "wait --for=condition=established",
    },
    "operator-crds": {
        "action": "setup-dynamo-operator",
        "step": "Wait for operator CRDs to be established",
        "needle": "wait --for=condition=established",
    },
    "operator-deployments": {
        "action": "setup-dynamo-operator",
        "step": "Wait for operator Deployments to be available",
        "needle": "--for=condition=Available",
    },
    "verify-operator-pod": {
        **VERIFY_OPERATOR_STEP,
        "needle": "--field-selector=status.phase=Running",
    },
    "verify-operator-image": {
        **VERIFY_OPERATOR_STEP,
        "needle": "initContainerStatuses",
    },
    "verify-grove-mutating-webhook": {
        **VERIFY_OPERATOR_STEP,
        "needle": "mutatingwebhookconfiguration/",
    },
    "verify-grove-validating-webhook": {
        **VERIFY_OPERATOR_STEP,
        "needle": "validatingwebhookconfiguration/",
    },
    "restart-operator-secret": {
        **RESTART_OPERATOR_STEP,
        "needle": "get secret webhook-server-cert",
    },
    "restart-operator-rollout": {
        **RESTART_OPERATOR_STEP,
        "needle": "rollout status deployment/",
    },
}


@pytest.mark.parametrize("site", list(WRAPPED_KUBECTL_CALLS))
def test_setup_steps_retry_a_tunnel_drop_in_each_kubectl_read_and_wait(
    stubs, monkeypatch, site
):
    case = WRAPPED_KUBECTL_CALLS[site]
    needle = case["needle"]
    write_executable(stubs / "bin" / "vcluster", "#!/bin/sh\nexit 0\n")
    monkeypatch.setenv("FAIL_MATCH", needle)
    monkeypatch.setenv("FAILURES", "1")
    # kubectl 1.36's answer while the port-forward is down.
    monkeypatch.setenv("ERROR", TRANSIENT_ERRORS["refused"])
    monkeypatch.setenv("RESPONSES", json.dumps(case.get("responses", [])))
    for name, value in case.get("env", {}).items():
        monkeypatch.setenv(name, value)
    command, workspace, env = prepare_action_step(
        stubs, case["action"], case["step"], case.get("context", {})
    )
    if "then" in case:
        script = stubs / "step.sh"
        head, cut, _ = script.read_text().partition(
            "\nverify_dynamo_admission v1alpha1 smoke_v1alpha1\n"
        )
        assert cut
        script.write_text(f"{head}\n{case['then']}\n")

    result = subprocess.run(
        command, capture_output=True, text=True, timeout=8, cwd=workspace, env=env
    )

    assert result.returncode == 0, result.stdout + result.stderr
    calls = [
        call["args"]
        for call in kubectl_calls(stubs)
        if needle in " ".join(call["args"])
    ]
    # The refused call and its retry, both through retry_kubectl.
    assert len(calls) >= 2 and calls[0] == calls[1]
    assert calls[0][0] == "--request-timeout=30s"
    assert any(
        line.startswith(f"{MARKER}kubectl attempt 2/")
        for line in result.stderr.splitlines()
    )
    if "stdout" in case:
        assert case["stdout"] in result.stdout


PLATFORM_CONTEXT = {
    "inputs.registry": "",
    "inputs.repository": "",
    "inputs.operator_tag": "",
    "inputs.checkpoint_enabled": "false",
    "inputs.planner_image": "",
}


def run_platform_step(tmp_path, reset_existing):
    (tmp_path / "workspace/deploy/helm/charts/platform").mkdir(parents=True)
    return run_action_step(
        tmp_path,
        "setup-dynamo-operator",
        "Install Dynamo platform via Helm",
        {**PLATFORM_CONTEXT, "inputs.reset_existing": reset_existing},
    )


def test_platform_step_installs_with_bounds_and_without_client_openapi(stubs):
    result = run_platform_step(stubs, "true")

    assert result.returncode == 0, result.stdout + result.stderr
    (upgrade,) = [
        call["args"] for call in helm_calls(stubs) if call["args"][0] == "upgrade"
    ]
    assert "--disable-openapi-validation" in upgrade
    assert (
        timeouts(stubs)[0]
        == "--verbose --kill-after=10s 25m bash -euo pipefail /dev/fd/3"
    )
    assert any(
        line.startswith("--kill-after=5s 420s helm upgrade") for line in timeouts(stubs)
    )


def test_platform_step_does_not_wait_for_its_own_pending_revision(stubs, monkeypatch):
    # A non-owner's first attempt lost the tunnel after it created revision 1.
    monkeypatch.setenv("LEAVE_PENDING", "pending-install")
    monkeypatch.setenv("ERROR", HELM_RELEASE_WRITE_EOF)
    monkeypatch.setenv("FAILURES", "1")

    result = run_platform_step(stubs, "false")

    assert result.returncode == 1
    assert "not waiting for it" in result.stdout
    assert "adopting it" not in result.stdout
    assert "status" not in helm_commands(stubs)


@pytest.mark.parametrize(
    "revisions,history_error,error",
    [
        # H1: another job's install was pending before this step started.
        (
            [{"revision": 1, "status": "pending-install"}],
            None,
            HELM_UNREACHABLE_EOF,
        ),
        # H1b: another job's install started while this step waited to retry.
        ([], None, HELM_UNREACHABLE_EOF),
        # H1b with the tunnel down from the start: no history to compare.
        ([], HELM_UNREACHABLE_EOF, HELM_UNREACHABLE_EOF),
        # H1b after the other steps that come before the release write.
        ([], None, HELM_HISTORY_QUERY_REFUSED),
        ([], None, HELM_CRD_INSTALL_EOF),
        ([], None, HELM_API_VERSIONS_REFUSED),
        ([], None, HELM_TEMPLATE_LOOKUP_EOF),
    ],
    ids=[
        "h1-pending-before-the-call",
        "h1b-pending-during-the-call",
        "h1b-unreadable-history",
        "h1b-after-history-query",
        "h1b-after-crd-install",
        "h1b-after-api-versions",
        "h1b-after-template-lookup",
    ],
)
def test_platform_step_adopts_another_jobs_pending_install_after_a_failed_attempt(
    stubs, monkeypatch, revisions, history_error, error
):
    # The first attempt failed before it could write the release.
    monkeypatch.setenv("REVISIONS", json.dumps(revisions))
    if not revisions:
        monkeypatch.setenv("LEAVE_PENDING", "pending-install")
    if history_error:
        monkeypatch.setenv("HISTORY_ERROR", history_error)
    monkeypatch.setenv("ERROR", error)
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv("STATUS_DEPLOYED_AFTER", "2")

    result = run_platform_step(stubs, "false")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "dynamo-platform was installed concurrently; adopting it" in result.stdout
    assert "not waiting for it" not in result.stdout
    release_calls = [c for c in helm_commands(stubs) if c not in ("repo", "dep")]
    assert release_calls == ["history", "upgrade", "upgrade"] + ["status"] * 3


@starts_no_shell
def test_setup_steps_skip_openapi_downloads_only_where_pinned():
    # The flags skip an OpenAPI download: through the tunnel, or through the
    # host API for "Create host namespace". Both API servers check fields
    # themselves, so kubectl and helm make no schema check of their own with
    # or without the flags. This pins the commands that carry the flags, so
    # comment lines do not count.
    skipped = {"--validate=false": set(), "--disable-openapi-validation": set()}
    for action in ("connect-vcluster", "setup-dynamo-operator", "setup-snapshot-agent"):
        steps = yaml.safe_load((ACTIONS / action / "action.yml").read_text())["runs"][
            "steps"
        ]
        for step in steps:
            script = "\n".join(
                line
                for line in step.get("run", "").splitlines()
                if not line.lstrip().startswith("#")
            )
            for flag, names in skipped.items():
                if flag in script:
                    names.add(step["name"])
    # Server-side apply calls through retry_kubectl.
    assert skipped["--validate=false"] == {
        "Create host namespace",
        "Create HF token secret",
        "Create shared model cache PV/PVC",
        "Install snapshot CRDs for checkpoint",
    }
    # helm installs through retry_helm.
    assert skipped["--disable-openapi-validation"] == {
        "Install Dynamo platform via Helm",
        "Install snapshot-agent",
    }


def test_platform_step_adopts_a_concurrent_install(stubs, monkeypatch):
    # Another job's install was in flight before this step started.
    monkeypatch.setenv(
        "REVISIONS", json.dumps([{"revision": 1, "status": "pending-install"}])
    )
    monkeypatch.setenv("STATUS_DEPLOYED_AFTER", "2")

    result = run_platform_step(stubs, "false")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "dynamo-platform was installed concurrently; adopting it" in result.stdout
    assert helm_commands(stubs).count("status") == 3


@pytest.mark.parametrize(
    "action", ["connect-vcluster", "setup-dynamo-operator", "setup-snapshot-agent"]
)
@starts_no_shell
def test_actions_load_scripts_from_their_own_checkout(action):
    # cross-version-compatibility.yml checks out an older ref into the
    # workspace, so a workspace path can load an older script or none.
    steps = yaml.safe_load((ACTIONS / action / "action.yml").read_text())["runs"][
        "steps"
    ]
    users = [step for step in steps if "/scripts/" in step.get("run", "")]
    assert users
    for step in users:
        assert step["env"]["ACTION_PATH"] == "${{ github.action_path }}"
        for script in re.findall(r'"\$\{ACTION_PATH\}/([^"]+)"', step["run"]):
            assert (ACTIONS / action / script).resolve().is_file(), script
        assert "github.workspace }}/.github/scripts" not in step["run"]


@pytest.mark.parametrize(
    "action", ["connect-vcluster", "setup-dynamo-operator", "setup-snapshot-agent"]
)
@starts_no_shell
def test_tunnel_state_prints_on_failure_or_cancel(action):
    steps = yaml.safe_load((ACTIONS / action / "action.yml").read_text())["runs"][
        "steps"
    ]
    printers = [
        step
        for step in steps
        if "show_vcluster_port_forward_state.sh" in step.get("run", "")
    ]
    assert len(printers) == 1
    assert printers[0]["if"] == "failure() || cancelled()"
    # No step prints the tunnel logs on failure() alone.
    assert not any(
        ".vcluster-port-forward" in step.get("run", "")
        and step is not printers[0]
        and step.get("if") == "failure()"
        for step in steps
    )


def test_tunnel_state_shows_pid_state_and_log_tails(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".vcluster-port-forward.pid").write_text("4242\n")
    (workspace / ".vcluster-port-forward-watchdog.pid").write_text("not-a-pid\n")
    (workspace / ".vcluster-port-forward.log").write_text(
        "Forwarding from 127.0.0.1:8443 -> 443\n"
        + "Handling connection for 8443\n" * 500
        + "error: lost connection to pod\n"
    )
    (workspace / ".vcluster-port-forward-watchdog.log").write_text(
        "[t] started port-forward pid 4242\n"
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    write_executable(
        bin_dir / "ps", '#!/bin/sh\necho "4242 1 S 00:42 kubectl port-forward"\n'
    )
    env = shell_environment()
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"

    result = subprocess.run(
        ["bash", str(STATE_SCRIPT), str(workspace)],
        capture_output=True,
        text=True,
        timeout=5,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "4242 1 S 00:42 kubectl port-forward" in out
    assert "No pid in " in out
    assert "error: lost connection to pod" in out
    assert "Forwarding from 127.0.0.1:8443 -> 443" in out
    assert "Handling connection for 8443" not in out
    assert "[t] started port-forward pid 4242" in out
    assert out.count("::group::") == out.count("::endgroup::") == 2


def flat_patterns(patterns):
    for pattern in patterns:
        if isinstance(pattern, list):
            yield from flat_patterns(pattern)
        else:
            yield pattern


def filter_matches(path, patterns):
    patterns = list(flat_patterns(patterns))
    positive = [p for p in patterns if not p.startswith("!")]
    negative = [p[1:] for p in patterns if p.startswith("!")]
    return any(fnmatch.fnmatchcase(path, p) for p in positive) and not any(
        fnmatch.fnmatchcase(path, p) for p in negative
    )


@starts_no_shell
def test_vcluster_scripts_run_the_vcluster_lanes():
    filters = yaml.safe_load((REPO / ".github/filters.yaml").read_text())
    scripts = set()
    for action in ("connect-vcluster", "setup-dynamo-operator", "setup-snapshot-agent"):
        text = (ACTIONS / action / "action.yml").read_text()
        scripts.update(
            re.findall(r"\$\{ACTION_PATH\}/\.\./\.\./scripts/([\w.-]+)", text)
        )
    assert {"retry_kubectl.sh", "vcluster_port_forward_watchdog.sh"} <= scripts
    # operator and deploy gate the deploy and DGDR lanes; snapshot gates the
    # checkpoint lanes.
    for script in sorted(scripts):
        for name in ("operator", "deploy", "snapshot"):
            assert filter_matches(f".github/scripts/{script}", filters[name]), (
                script,
                name,
            )


def test_collects_logs_without_live_tunnel(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".vcluster-port-forward.log").write_text("tunnel lost\n")
    (workspace / ".vcluster-port-forward-watchdog.log").write_text("restart\n")
    (workspace / ".kubeconfig-vcluster").write_text("credentials must not be uploaded")
    curl = tmp_path / "curl"
    curl.write_text("#!/bin/sh\nexit 7\n")
    curl.chmod(0o755)
    monkeypatch.setenv("GITHUB_WORKSPACE", str(workspace))
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    output = tmp_path / "diagnostics"
    script = SCRIPTS / "collect_vcluster_diagnostics.sh"

    result = subprocess.run(
        ["bash", str(script), str(output)],
        capture_output=True,
        text=True,
        timeout=5,
        env=shell_environment(),
    )

    assert result.returncode == 0, result.stderr
    assert sorted(path.name for path in output.iterdir()) == [
        "vcluster-port-forward-status.log",
        "vcluster-port-forward-watchdog.log",
        "vcluster-port-forward.log",
    ]
    assert (output / "vcluster-port-forward.log").read_text() == "tunnel lost\n"
    assert (
        "healthz_unreachable=true"
        in (output / "vcluster-port-forward-status.log").read_text()
    )


# The watchdog tests run the real script against fakes on a simulated clock in
# $SIM/clock. Forward n behaves as PF_n (else PF_DEFAULT) says, in seconds
# after its start: ready=S prints "Forwarding from" (never: not at all),
# answer=S answers probes, hang=A-B lets probes time out, exit=S exits, and
# ignore_term ignores SIGTERM. Events go to $SIM/events as "t=<clock> ...".

SIM_KUBECTL = """#!/bin/sh
[ "$1" = port-forward ] || exit 1
touch "$SIM/starts"
n=$(( $(wc -l < "$SIM/starts") + 1 ))
now=$(cat "$SIM/clock")
eval "spec=\\${PF_$n:-\\$PF_DEFAULT}"
echo "t=$now start $n pid=$$" >> "$SIM/events"
while read -r _ other _; do
    if [ -e "$SIM/printed_$other" ] && kill -0 "$other" 2>/dev/null; then
        echo "$n $$ $now" >> "$SIM/starts"
        echo "$n $now" > "$SIM/pf_$$"
        echo "Unable to listen on port 8443: address already in use"
        exit 1
    fi
done < "$SIM/starts"
echo "$n $$ $now" >> "$SIM/starts"
case " $spec " in *" ignore_term "*) trap '' TERM ;; esac
ready=0
for kv in $spec; do
    case "$kv" in ready=*) ready=${kv#ready=} ;; esac
done
if [ "$ready" = 0 ]; then
    echo "Forwarding from 127.0.0.1:8443 -> 443"
    : > "$SIM/printed_$$"
fi
echo "$n $now" > "$SIM/pf_$$"
# No exec: the watchdog checks the kubectl arguments in the command line.
/bin/sleep 600 &
wait
"""

SIM_CURL = """#!/bin/sh
url="" max_time=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --max-time) max_time=$2; shift 2 ;;
        --connect-timeout|-o) shift 2 ;;
        -*) shift ;;
        *) url=$1; shift ;;
    esac
done
now=$(cat "$SIM/clock")
listener=""
if [ -e "$SIM/starts" ]; then
    while read -r n pid start; do
        if [ -e "$SIM/printed_$pid" ] && kill -0 "$pid" 2>/dev/null; then
            listener="$n $start"
        fi
    done < "$SIM/starts"
fi
case "$url" in
    */healthz)
        rc=7
        if [ -n "$listener" ]; then
            set -- $listener
            eval "spec=\\${PF_$1:-\\$PF_DEFAULT}"
            rel=$(( now - $2 ))
            answer=0 hang_from=-1 hang_to=-1
            for kv in $spec; do
                case "$kv" in
                    answer=*) answer=${kv#answer=} ;;
                    hang=*) range=${kv#hang=}; hang_from=${range%-*}; hang_to=${range#*-} ;;
                esac
            done
            if [ "$rel" -lt "$answer" ] || { [ "$rel" -ge "$hang_from" ] && [ "$rel" -lt "$hang_to" ]; }; then
                echo $(( now + max_time )) > "$SIM/clock"
                rc=28
            else
                rc=0
            fi
        fi
        echo "t=$now probe max_time=$max_time rc=$rc" >> "$SIM/events"
        ;;
    *)
        if [ -n "$listener" ]; then rc=0; else rc=7; fi
        echo "t=$now portcheck rc=$rc" >> "$SIM/events"
        ;;
esac
exit "$rc"
"""

SIM_SLEEP = """#!/bin/sh
# Let the newest port-forward write its start record first.
pid=$(cat "$PID_FILE" 2>/dev/null)
i=0
while [ -n "$pid" ] && [ ! -e "$SIM/pf_$pid" ] && [ "$i" -lt 300 ]; do
    /bin/sleep 0.01
    i=$((i + 1))
done
/bin/sleep 0.01
now=$(( $(cat "$SIM/clock") + ${1%.*} ))
echo "$now" > "$SIM/clock"
echo "t=$now sleep $1" >> "$SIM/events"
if [ -e "$SIM/starts" ]; then
    while read -r n fpid start; do
        kill -0 "$fpid" 2>/dev/null || continue
        eval "spec=\\${PF_$n:-\\$PF_DEFAULT}"
        ready=0 exit_at=never
        for kv in $spec; do
            case "$kv" in
                ready=*) ready=${kv#ready=} ;;
                exit=*) exit_at=${kv#exit=} ;;
            esac
        done
        if [ "$ready" != never ] && [ ! -e "$SIM/printed_$fpid" ] && [ "$now" -ge $(( start + ready )) ]; then
            echo "Forwarding from 127.0.0.1:8443 -> 443" >> "$PF_LOG"
            : > "$SIM/printed_$fpid"
        fi
        if [ "$exit_at" != never ] && [ "$now" -ge $(( start + exit_at )) ]; then
            echo "t=$now exit $n" >> "$SIM/events"
            kill -KILL "$fpid" 2>/dev/null
            j=0
            while kill -0 "$fpid" 2>/dev/null && [ "$j" -lt 300 ]; do
                /bin/sleep 0.01
                j=$((j + 1))
            done
        fi
    done < "$SIM/starts"
fi
if [ "$now" -ge "$SIM_END" ]; then
    echo "t=$now end" >> "$SIM/events"
    kill -KILL 0
fi
"""


def run_watchdog(
    tmp_path,
    end,
    default="",
    adopted_pid=None,
    script=WATCHDOG_SCRIPT,
    kubectl=SIM_KUBECTL,
    **forwards,
):
    sim = tmp_path / "sim"
    sim.mkdir()
    (sim / "clock").write_text("0")
    if adopted_pid is not None:
        # The fake sleep waits for this record of each port-forward in the pid file.
        (sim / f"pf_{adopted_pid}").write_text("0 0\n")
    bin_dir = tmp_path / "simbin"
    bin_dir.mkdir()
    write_executable(bin_dir / "kubectl", kubectl)
    write_executable(bin_dir / "curl", SIM_CURL)
    write_executable(bin_dir / "sleep", SIM_SLEEP)
    pid_file = tmp_path / "pf.pid"
    pf_log = tmp_path / "pf.log"
    env = shell_environment()
    env.update(
        PATH=f"{bin_dir}{os.pathsep}{env['PATH']}",
        SIM=str(sim),
        PID_FILE=str(pid_file),
        PF_LOG=str(pf_log),
        SIM_END=str(end),
        PF_DEFAULT=default,
        **forwards,
    )
    process = subprocess.Popen(
        ["bash", str(script), str(pid_file), str(pf_log), "ns", "vc"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=25)
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return output, lines(sim / "events"), pf_log.read_text() if pf_log.exists() else ""


def event_times(events, kind):
    return [int(event.split()[0][2:]) for event in events if event.split()[1] == kind]


def probe_results(events):
    return [event.rsplit("rc=", 1)[1] for event in events if " probe " in event]


@pytest.mark.timeout(30)
def test_watchdog_replaces_an_exited_port_forward_within_a_second(tmp_path):
    output, events, _ = run_watchdog(tmp_path, end=30, PF_1="exit=17")

    assert event_times(events, "exit") == [17]
    assert event_times(events, "start") == [0, 17], output


@pytest.mark.timeout(30)
def test_watchdog_backs_off_after_failed_starts(tmp_path):
    output, events, _ = run_watchdog(
        tmp_path, end=25, PF_1="ready=never exit=2", PF_2="ready=never exit=2"
    )

    # A port-forward that exits within 10 s of its start without printing
    # "Forwarding from" is replaced after 5 s.
    assert event_times(events, "start") == [0, 7, 14], output


@pytest.mark.timeout(30)
def test_watchdog_replaces_a_started_port_forward_that_exits_soon(tmp_path):
    output, events, _ = run_watchdog(tmp_path, end=10, PF_1="exit=2")

    assert event_times(events, "start") == [0, 2], output


@pytest.mark.timeout(30)
def test_watchdog_backs_off_after_repeated_quick_exits(tmp_path):
    # Every port-forward prints "Forwarding from" and exits 1 s after its start.
    output, events, _ = run_watchdog(tmp_path, end=30, default="exit=1")

    # The first quick exit is replaced at once; the next ones after 1, 2, 4
    # and then 8 s.
    assert event_times(events, "start") == [0, 1, 3, 6, 11, 20, 29], output
    backoffs = re.findall(r"(\d+) quick exits in a row; backing off (\d+)s", output)
    assert backoffs == [("2", "1"), ("3", "2"), ("4", "4"), ("5", "8"), ("6", "8")]


@pytest.mark.timeout(30)
def test_watchdog_ends_a_row_of_quick_exits_after_a_long_run(tmp_path):
    output, events, _ = run_watchdog(
        tmp_path, end=30, PF_1="exit=1", PF_2="exit=1", PF_3="exit=12", default="exit=1"
    )

    # 0 -> 1 (first quick exit), 1 -> 3 (second, 1 s), 3 runs 12 s and exits at
    # 15, which ends the row: 15 (at once), 16 (first again), 18 (1 s), 21 (2 s).
    assert event_times(events, "start")[:7] == [0, 1, 3, 15, 16, 18, 21], output


@pytest.mark.timeout(30)
def test_watchdog_waits_for_a_slow_port_forward(tmp_path):
    # In CI, new port-forwards took up to 8.8 s to answer.
    output, events, _ = run_watchdog(tmp_path, end=30, PF_1="ready=8 answer=9")

    assert event_times(events, "start") == [0], output
    # No probe runs before the port-forward prints "Forwarding from".
    assert min(event_times(events, "probe")) == 8
    assert "replacing" not in output


@pytest.mark.timeout(30)
def test_watchdog_replaces_a_port_forward_that_never_starts(tmp_path):
    output, events, _ = run_watchdog(tmp_path, end=45, PF_1="ready=never")

    starts = event_times(events, "start")
    assert len(starts) == 2, output
    assert 30 <= starts[1] <= 32
    assert not [t for t in event_times(events, "probe") if t < 30]
    assert "did not print 'Forwarding from' within 30s" in output


@pytest.mark.timeout(30)
def test_watchdog_keeps_a_port_forward_through_one_failed_probe(tmp_path):
    output, events, _ = run_watchdog(tmp_path, end=30, PF_1="hang=10-14")

    assert "28" in probe_results(events)
    assert event_times(events, "start") == [0], output


@pytest.mark.timeout(30)
def test_watchdog_replaces_a_hung_port_forward_after_three_failed_probes(tmp_path):
    output, events, _ = run_watchdog(tmp_path, end=40, PF_1="hang=10-1000")

    starts = event_times(events, "start")
    assert len(starts) == 2, output
    before_restart = [
        event.rsplit("rc=", 1)[1]
        for event in events
        if " probe " in event and int(event.split()[0][2:]) < starts[1]
    ]
    assert before_restart[-4:] == ["0", "28", "28", "28"]
    # Every probe waits up to 5 s for an answer.
    assert {event.split()[2] for event in events if " probe " in event} == {
        "max_time=5"
    }
    assert "3 probes in a row failed; replacing port-forward pid" in output


@pytest.mark.timeout(30)
def test_watchdog_replaces_a_hung_port_forward_that_a_kubectl_wrapper_started(
    tmp_path,
):
    # The wrapper execs the real binary under another name.
    real = tmp_path / "real/kubectl.real"
    real.parent.mkdir()
    write_executable(real, SIM_KUBECTL)
    output, events, pf_log = run_watchdog(
        tmp_path,
        end=40,
        kubectl=f'#!/bin/sh\nexec {real} "$@"\n',
        PF_1="hang=10-1000",
    )

    assert "3 probes in a row failed; replacing port-forward pid" in output, output
    assert "leaving it alone" not in output
    assert len(event_times(events, "start")) == 2, output
    assert "address already in use" not in pf_log


@pytest.mark.timeout(30)
def test_watchdog_sends_no_sigterm_to_a_pid_that_is_not_its_port_forward(tmp_path):
    # The watchdog watches a pid that another program has now, as after the
    # system reused the pid of its port-forward. This copy of the script skips
    # the check at adoption to get there.
    adopt = "if pf_running && pf_is_ours; then"
    text = WATCHDOG_SCRIPT.read_text()
    assert text.count(adopt) == 1
    script = tmp_path / "watchdog.sh"
    script.write_text(text.replace(adopt, "if pf_running; then"))
    other = subprocess.Popen(["sleep", "600"], start_new_session=True)
    try:
        (tmp_path / "pf.pid").write_text(f"{other.pid}\n")
        output, _, _ = run_watchdog(
            tmp_path, end=10, adopted_pid=other.pid, script=script
        )

        assert f"replacing port-forward pid {other.pid}" in output, output
        assert (
            f"pid {other.pid} is not a kubectl port-forward to the vCluster; "
            "leaving it alone"
        ) in output
        assert other.poll() is None, output
    finally:
        stop_group(other)
        other.wait()


@pytest.mark.timeout(30)
def test_watchdog_sends_no_sigkill_after_its_pid_starts_another_program(tmp_path):
    # The adopted port-forward execs a program that ignores SIGTERM when it
    # gets SIGTERM, so its pid runs another program when SIGKILL is due.
    directory = tmp_path / "lookalike"
    directory.mkdir()
    (directory / "port-forward").write_text(
        "trap 'exec -a other /bin/bash -c \"trap \\\"\\\" TERM; /bin/sleep 600 & wait\"' TERM\n"
        "/bin/sleep 600 &\n"
        "while :; do wait; done\n"
    )
    other = subprocess.Popen(
        ["kubectl", "port-forward", "-n", "ns", "svc/vc", "8443:443"],
        executable="/bin/bash",
        cwd=directory,
        env=shell_environment(),
        start_new_session=True,
    )
    try:
        (tmp_path / "pf.pid").write_text(f"{other.pid}\n")
        output, _, _ = run_watchdog(tmp_path, end=15, adopted_pid=other.pid)

        assert f"watching running port-forward pid {other.pid}" in output, output
        assert (
            f"pid {other.pid} is not a kubectl port-forward to the vCluster; "
            "leaving it alone"
        ) in output
        assert "sending SIGKILL" not in output, output
        assert other.poll() is None, output
    finally:
        stop_group(other)
        other.wait()


@pytest.mark.timeout(30)
def test_watchdog_kills_a_port_forward_that_ignores_sigterm(tmp_path):
    output, events, pf_log = run_watchdog(
        tmp_path, end=45, PF_1="hang=10-1000 ignore_term"
    )

    assert "still runs 5s after SIGTERM; sending SIGKILL" in output
    starts = event_times(events, "start")
    assert len(starts) == 2, output
    # The next port-forward starts only once the old one left the port.
    assert "address already in use" not in pf_log
    port_checks = [event for event in events if " portcheck " in event]
    assert port_checks[-1].endswith("rc=7")


def start_lookalike(tmp_path, *argv):
    # A process with argv as its command line that runs until a signal: bash
    # runs the file argv[1] from tmp_path/lookalike.
    directory = tmp_path / "lookalike"
    directory.mkdir(exist_ok=True)
    (directory / argv[1]).write_text("/bin/sleep 600 &\nwait\n")
    return subprocess.Popen(
        argv,
        executable="/bin/bash",
        cwd=directory,
        env=shell_environment(),
        start_new_session=True,
    )


@pytest.mark.timeout(30)
def test_watchdog_watches_a_running_port_forward(tmp_path):
    # A port-forward started before the watchdog, which does not answer, with
    # the command line of the kubectl binary. Its parent reaps it, as the
    # runner does for a port-forward of an earlier step.
    existing = start_lookalike(
        tmp_path, "kubectl", "port-forward", "-n", "ns", "svc/vc", "8443:443"
    )
    reaper = threading.Thread(target=existing.wait, daemon=True)
    reaper.start()
    try:
        (tmp_path / "pf.pid").write_text(f"{existing.pid}\n")
        output, events, _ = run_watchdog(tmp_path, end=20, adopted_pid=existing.pid)

        assert f"watching running port-forward pid {existing.pid}" in output
        # It failed probes at 1, 2 and 3 s; the watchdog stopped it at 4 s
        # and started its own.
        reaper.join(timeout=5)
        assert existing.returncode == -signal.SIGTERM
        assert event_times(events, "start") == [4], output
    finally:
        stop_group(existing)


@pytest.mark.timeout(30)
@pytest.mark.parametrize("owner", ["sleep", "port-forward to another vCluster"])
def test_watchdog_leaves_a_process_that_is_not_its_port_forward(tmp_path, owner):
    # A stale pid file can name a pid that another process has now. No probe
    # answers until the watchdog starts a port-forward.
    if owner == "sleep":
        other = subprocess.Popen(["sleep", "600"], start_new_session=True)
    else:
        other = start_lookalike(
            tmp_path, "kubectl", "port-forward", "-n", "ns", "svc/other", "8443:443"
        )
    try:
        (tmp_path / "pf.pid").write_text(f"{other.pid}\n")
        output, events, _ = run_watchdog(tmp_path, end=10, adopted_pid=other.pid)

        assert "watching running port-forward" not in output
        assert (
            f"pid {other.pid} is not a kubectl port-forward to the vCluster; "
            "leaving it alone"
        ) in output
        assert other.poll() is None, output
        assert event_times(events, "start") == [0], output
    finally:
        stop_group(other)
        other.wait()


@pytest.mark.timeout(30)
def test_watchdog_keeps_a_port_forward_that_has_not_run_kubectl_yet(tmp_path):
    # From fork to exec, a new port-forward has the watchdog's command line.
    # This version of the script keeps it there for 1 s.
    start = 'kubectl "${pf_args[@]}" >> "${log_file}" 2>&1 &'
    held = '{ /bin/sleep 1; exec kubectl "${pf_args[@]}"; } >> "${log_file}" 2>&1 &'
    text = WATCHDOG_SCRIPT.read_text()
    assert text.count(start) == 1
    script = tmp_path / "watchdog.sh"
    script.write_text(text.replace(start, held))
    output, events, _ = run_watchdog(tmp_path, end=12, script=script)

    assert "exited" not in output
    assert event_times(events, "start") == [0], output


@pytest.mark.timeout(30)
def test_watchdog_stops_a_port_forward_that_has_not_run_kubectl_by_its_start_grace(
    tmp_path,
):
    # This version of the script keeps the first port-forward before its exec
    # until another one runs kubectl, so it still has the watchdog's command
    # line when its 30 s start grace ends. It writes its own start record,
    # which the fake sleep waits for.
    start = 'kubectl "${pf_args[@]}" >> "${log_file}" 2>&1 &'
    held = (
        '{ if [ ! -e "$SIM/held" ]; then : > "$SIM/held"; '
        'echo "0 0" > "$SIM/pf_$BASHPID"; '
        'while [ ! -e "$SIM/starts" ]; do /bin/sleep 0.01; done; fi; '
        'exec kubectl "${pf_args[@]}"; } >> "${log_file}" 2>&1 &'
    )
    text = WATCHDOG_SCRIPT.read_text()
    assert text.count(start) == 1
    script = tmp_path / "watchdog.sh"
    script.write_text(text.replace(start, held))
    output, events, _ = run_watchdog(tmp_path, end=40, script=script)

    assert "did not print 'Forwarding from' within 30s" in output, output
    assert "leaving it alone" not in output, output
    # SIGTERM ended it before its exec, so only its replacement ran kubectl.
    assert len(event_times(events, "start")) == 1, output


# Fakes for the connect step: the port-forward answers once it runs, and
# vcluster prints a kubeconfig.
CONNECT_KUBECTL = """#!/bin/sh
echo "$*" >> "$WORK/kubectl-calls"
case "$*" in
    port-forward*)
        echo "Forwarding from 127.0.0.1:8443 -> 443"
        : > "$WORK/listening"
        # No exec: the watchdog checks the kubectl arguments in the command line.
        /bin/sleep 600 &
        wait ;;
    *"get pod"*) echo "pod/vc-0" ;;
    *) echo ok ;;
esac
"""

CONNECT_CURL = """#!/bin/sh
for arg in "$@"; do url=$arg; done
case "$url" in
    */healthz) [ -e "$WORK/listening" ] ;;
    *) exit 7 ;;
esac
"""

CONNECT_VCLUSTER = """#!/bin/sh
echo "vcluster $*" >> "$WORK/kubectl-calls"
printf 'apiVersion: v1\\nkind: Config\\n'
"""


# The watchdog's log lines come 1 s late.
SLOW_DATE = """#!/bin/sh
[ "$*" != "-u +%FT%TZ" ] || /bin/sleep 1
exec /bin/date "$@"
"""


def wait_for_text(path, text, timeout=5):
    # Read the file until it holds text, for at most timeout seconds.
    deadline = time.monotonic() + timeout
    while True:
        content = path.read_text() if path.exists() else ""
        if text in content or time.monotonic() >= deadline:
            return content
        time.sleep(0.05)


def run_connect_step(tmp_path, listening=False, action_path=None, fakes=None):
    # A second call runs the step again in the same workspace with the fakes
    # of the first: writing a fake while the first watchdog runs it can fail
    # with "Text file busy".
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    if listening:
        (work / "listening").touch()
    bin_dir = tmp_path / "connectbin"
    if not bin_dir.exists():
        bin_dir.mkdir()
        write_executable(bin_dir / "kubectl", CONNECT_KUBECTL)
        write_executable(bin_dir / "curl", CONNECT_CURL)
        write_executable(bin_dir / "vcluster", CONNECT_VCLUSTER)
        write_executable(bin_dir / "timeout", TIMEOUT_STUB)
        write_executable(bin_dir / "sleep", "#!/bin/sh\nexec /bin/sleep 0.05\n")
        for name, text in (fakes or {}).items():
            write_executable(bin_dir / name, text)
    context = {"inputs.vcluster_name": "vc", "inputs.vcluster_namespace": "ns"}
    if action_path is not None:
        context["github.action_path"] = str(action_path)
    command, workspace, env = prepare_action_step(
        tmp_path, "connect-vcluster", "Connect to vCluster", context
    )
    env.update(
        PATH=f"{bin_dir}{os.pathsep}{env['PATH']}",
        WORK=str(work),
        TIMEOUTS=str(work / "timeouts"),
        CLOCK=str(work / "clock"),
        TMPDIR=str(tmp_path),
    )
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=workspace,
        env=env,
        start_new_session=True,
    )
    return process, workspace, work


def stop_group(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


@pytest.mark.timeout(30)
def test_connect_step_lets_the_watchdog_own_the_port_forward(tmp_path):
    process, workspace, work = run_connect_step(tmp_path, fakes={"date": SLOW_DATE})
    try:
        out, err = process.communicate(timeout=20)
        assert process.returncode == 0, out + err
        calls = lines(work / "kubectl-calls")
        # The watchdog, from the action's own checkout, started the only port-forward.
        assert [call for call in calls if call.startswith("port-forward")] == [
            "port-forward -n ns svc/vc 8443:443"
        ]
        # The watchdog runs on in the background and can log after the step ends.
        watchdog_log = wait_for_text(
            workspace / ".vcluster-port-forward-watchdog.log",
            "started port-forward pid ",
        )
        assert "started port-forward pid " in watchdog_log
        watchdog_pid = int(
            (workspace / ".vcluster-port-forward-watchdog.pid").read_text()
        )
        os.kill(watchdog_pid, 0)
        # No /readyz stability gate; the authenticated check runs with limits.
        assert not [call for call in calls if "/readyz" in call]
        assert (
            f"--kill-after=5s 90s kubectl --request-timeout=30s "
            f"--kubeconfig={workspace}/.kubeconfig-vcluster get ns"
        ) in lines(work / "timeouts")
        output = (tmp_path / "github_output").read_text()
        kubeconfig = base64.b64encode(b"apiVersion: v1\nkind: Config\n").decode()
        assert f"kubeconfig_base64={kubeconfig}\n" in output
    finally:
        stop_group(process)


@pytest.mark.timeout(30)
def test_connect_step_uses_a_running_watchdog(tmp_path):
    # The Self-bootstrap rerun path connects twice in one job.
    first, workspace, work = run_connect_step(tmp_path)
    try:
        out, err = first.communicate(timeout=12)
        assert first.returncode == 0, out + err
        pid_file = workspace / ".vcluster-port-forward-watchdog.pid"
        watchdog_pid = int(pid_file.read_text())
        second, _, _ = run_connect_step(tmp_path)
        try:
            out, err = second.communicate(timeout=12)
        finally:
            stop_group(second)
        assert second.returncode == 0, out + err
        assert f"Port-forward watchdog pid {watchdog_pid} is running" in out
        assert [
            call
            for call in lines(work / "kubectl-calls")
            if call.startswith("port-forward")
        ] == ["port-forward -n ns svc/vc 8443:443"]
        assert pid_file.read_text() == f"{watchdog_pid}\n"
    finally:
        stop_group(first)


@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    "owner, reused",
    [
        ("sleep", False),
        ("watchdog of another vCluster", False),
        ("watchdog of another workspace", False),
        ("watchdog of this vCluster", True),
    ],
)
def test_connect_step_checks_the_process_in_the_watchdog_pid_file(
    tmp_path, owner, reused
):
    # A stale pid file can name a pid that another process has now.
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    files = workspace
    if owner == "watchdog of another workspace":
        files = tmp_path / "other-workspace"
    if owner == "sleep":
        other = subprocess.Popen(["sleep", "600"], start_new_session=True)
    else:
        other = start_lookalike(
            tmp_path,
            "bash",
            "./vcluster_port_forward_watchdog.sh",
            f"{files}/.vcluster-port-forward.pid",
            f"{files}/.vcluster-port-forward.log",
            "ns",
            "other" if owner == "watchdog of another vCluster" else "vc",
        )
    try:
        (workspace / ".vcluster-port-forward-watchdog.pid").write_text(f"{other.pid}\n")
        # A reused watchdog starts no port-forward, so the API must answer already.
        process, workspace, work = run_connect_step(tmp_path, listening=reused)
        try:
            out, err = process.communicate(timeout=20)
        finally:
            stop_group(process)
        assert process.returncode == 0, out + err
        assert (f"Port-forward watchdog pid {other.pid} is running" in out) == reused
        assert [
            call
            for call in lines(work / "kubectl-calls")
            if call.startswith("port-forward")
        ] == ([] if reused else ["port-forward -n ns svc/vc 8443:443"])
        assert other.poll() is None
    finally:
        stop_group(other)
        other.wait()


@pytest.mark.timeout(30)
def test_connect_step_fails_clearly_without_the_watchdog_script(tmp_path):
    # An action checkout without the scripts directory.
    action_path = tmp_path / "checkout/.github/actions/connect-vcluster"
    action_path.mkdir(parents=True)
    process, workspace, work = run_connect_step(tmp_path, action_path=action_path)
    try:
        out, err = process.communicate(timeout=20)
        assert process.returncode == 1, out + err
        assert (
            "::error::Port-forward watchdog script not found at "
            f"{action_path}/../../scripts/vcluster_port_forward_watchdog.sh"
        ) in out
        # It fails before it waits for the pod or polls the API.
        assert not lines(work / "kubectl-calls")
        assert not (workspace / ".vcluster-port-forward-watchdog.pid").exists()
    finally:
        stop_group(process)


# These run the real timeout and sleep: a process group is what they test.
needs_gnu_timeout = pytest.mark.skipif(
    sys.platform != "linux" or not Path("/proc/self/stat").exists(),
    reason="needs GNU timeout and /proc (Linux)",
)

# Starts a child that keeps stdout and stderr open, then fails (MODE=fail) or
# hangs (MODE=hang). MODE=ignore-term hangs and ignores SIGTERM; MODE=killed
# dies of SIGKILL at once, as when the OOM killer ends it. It first records
# its process group, which is the group of retry_kubectl's timeout.
LEAVING_KUBECTL = """#!/bin/sh
read -r stat < /proc/$$/stat
set -- ${stat##*) }
echo "$3" > "$WORK/kubectl.pgid"
sleep 30 &
echo "$!" > "$WORK/child.pid"
echo "$$" > "$WORK/kubectl.pid"
if [ "$MODE" = fail ]; then
    echo 'Error from server (Forbidden): namespaces is forbidden' >&2
    exit 1
fi
if [ "$MODE" = ignore-term ]; then
    trap '' TERM
fi
if [ "$MODE" = killed ]; then
    kill -KILL $$
fi
exec sleep 30
"""


def process_alive(pid):
    # A killed process that nobody reaped yet is a zombie: it no longer runs.
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        # The read fails with ESRCH when the process is reaped after the open.
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def still_running(pids, seconds):
    # kill returns before the process it signals has exited.
    deadline = time.monotonic() + seconds
    while True:
        running = [pid for pid in pids if process_alive(pid)]
        if not running or time.monotonic() > deadline:
            return running
        time.sleep(0.05)


# Runs script with the fake kubectl. Returns the exit status, stdout, stderr,
# the seconds until the call ended, and the pids of the fake kubectl and its
# child that still run 5 s after that.
def run_leaving_kubectl(tmp_path, mode, script, wrapper=()):
    work = tmp_path / "work"
    work.mkdir()
    bin_dir = tmp_path / "leavebin"
    bin_dir.mkdir()
    write_executable(bin_dir / "kubectl", LEAVING_KUBECTL)
    env = shell_environment()
    env.update(
        PATH=f"{bin_dir}{os.pathsep}{env['PATH']}",
        WORK=str(work),
        MODE=mode,
        TMPDIR=str(tmp_path),
    )
    process = subprocess.Popen(
        [*wrapper, "bash", "-euo", "pipefail", "-c", script, "test", str(RETRY_SCRIPT)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    started = time.monotonic()
    try:
        out, err = process.communicate(timeout=8)
        elapsed = time.monotonic() - started
        pids = [int((work / name).read_text()) for name in ("kubectl.pid", "child.pid")]
        running = still_running(pids, seconds=5)
    finally:
        # A failed test can leave the fakes running in the attempt's process
        # group, which stop_group does not reach.
        stop_group(process)
        try:
            os.killpg(int((work / "kubectl.pgid").read_text()), signal.SIGKILL)
        except (OSError, ValueError):
            pass
        process.wait()
    return process.returncode, out, err, elapsed, running


@needs_gnu_timeout
def test_attempt_ends_when_kubectl_leaves_a_child_holding_stderr(tmp_path):
    # Without the group kill, tee waits for the child's 30 s.
    code, _, err, elapsed, running = run_leaving_kubectl(
        tmp_path, "fail", 'source "$1"; retry_kubectl get ns'
    )

    assert code == 1, err
    assert "namespaces is forbidden" in err
    assert elapsed < 5
    assert not running


@needs_gnu_timeout
def test_attempt_limit_stops_kubectl_and_its_children(tmp_path):
    # A 1 s attempt limit and no retries.
    code, _, err, elapsed, running = run_leaving_kubectl(
        tmp_path,
        "hang",
        'source "$1"; CI_RETRY_KUBECTL_SECONDS=1; CI_RETRY_DELAYS=(); retry_kubectl get ns',
    )

    assert code == 124, err
    assert (
        "kubectl attempt 1/1 was stopped at its 1s limit; no attempts are left" in err
    )
    assert elapsed < 5
    assert not running


@needs_gnu_timeout
@pytest.mark.parametrize(
    "mode,limits,outcome",
    [
        # timeout sends SIGKILL 1 s after the 1 s limit.
        (
            "ignore-term",
            "CI_RETRY_KUBECTL_SECONDS=1; CI_RETRY_KILL_SECONDS=1",
            "was stopped at its 1s limit",
        ),
        (
            "killed",
            "CI_RETRY_KUBECTL_SECONDS=5",
            "was killed by a signal before its 5s limit",
        ),
    ],
    ids=["at-the-limit", "before-the-limit"],
)
def test_sigkill_from_timeout_or_elsewhere_ends_an_attempt_with_137(
    tmp_path, mode, limits, outcome
):
    code, _, err, _, running = run_leaving_kubectl(
        tmp_path,
        mode,
        f'source "$1"; {limits}; CI_RETRY_DELAYS=(); retry_kubectl get ns',
    )

    assert code == 137, err
    assert f"kubectl attempt 1/1 {outcome}; no attempts are left" in err
    assert not running


@needs_gnu_timeout
def test_step_time_cap_stops_an_attempt_and_its_children(tmp_path):
    # A step's timeout signals its own group; the attempt runs in another one.
    code, _, err, elapsed, running = run_leaving_kubectl(
        tmp_path,
        "hang",
        'source "$1"; CI_RETRY_DELAYS=(); retry_kubectl get ns',
        wrapper=("timeout", "--kill-after=10s", "2s"),
    )

    assert code == 124, err
    assert elapsed < 6
    assert not running


@needs_gnu_timeout
@pytest.mark.parametrize("name,expected", [("TERM", 143), ("INT", 130), ("HUP", 129)])
def test_signal_between_the_fork_and_the_traps_still_stops_the_attempt(
    tmp_path, name, expected
):
    # Once kubectl runs, the DEBUG trap sends the signal to the attempt's
    # shell, which started timeout but has no traps that know its pid yet.
    script = (
        "set -T\n"
        """trap '[[ "$BASH_COMMAND" != "pid=\\$!" ]] || { """
        """until [[ -s "$WORK/kubectl.pid" ]]; do sleep 0.05; done; """
        f""": > "$WORK/signalled"; kill -{name} "$BASHPID"; }}' DEBUG\n"""
        'source "$1"; CI_RETRY_DELAYS=(); retry_kubectl get ns'
    )
    # A shell cannot trap a signal that was ignored when it started, as INT
    # is for a background job.
    code, _, err, elapsed, running = run_leaving_kubectl(
        tmp_path, "hang", script, wrapper=("env", f"--default-signal={name}")
    )

    assert (tmp_path / "work/signalled").exists()
    assert code == expected, err
    assert elapsed < 6
    assert not running


# Until timeout makes its group, the attempt's pid runs no command, and it
# can lose a signal: a background job ignores INT, and the fork of timeout
# can drop a TERM before its exec. The stop must not wait on such a pid.
@pytest.mark.parametrize(
    "job,name,expected",
    [("sleep 5", "INT", 130), ("(trap '' TERM; exec sleep 5)", "TERM", 143)],
    ids=["ignored-int", "ignored-term"],
)
def test_stop_ends_an_attempt_that_has_no_group_yet(job, name, expected):
    started = time.monotonic()
    # The pause lets the job ignore the signal before the stop sends it.
    result = run_bash(
        f'source "$1"; {job} & sleep 0.2; _ci_retry_stop "$!" {name} {expected}'
    )

    assert result.returncode == expected, result.stderr
    assert time.monotonic() - started < 3
