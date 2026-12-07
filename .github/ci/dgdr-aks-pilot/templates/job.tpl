# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
apiVersion: batch/v1
kind: Job
metadata:
  name: {{ .Release.Name }}
  annotations:
    helm.sh/hook: test
    helm.sh/hook-delete-policy: before-hook-creation
spec:
  activeDeadlineSeconds: 1800
  backoffLimit: 0
  ttlSecondsAfterFinished: 900
  template:
    spec:
      restartPolicy: Never
      automountServiceAccountToken: false
      enableServiceLinks: false
      nodeSelector:
        kubernetes.io/os: linux
        kubernetes.io/arch: amd64
      securityContext:
        runAsNonRoot: true
        runAsUser: 10000
        runAsGroup: 10000
        fsGroup: 10000
        seccompProfile:
          type: RuntimeDefault
      containers:
        - name: smoke
          image: docker.io/library/python:3.12-bookworm@sha256:d1f53c761efb83cc3c238a8ee02e85384c7482f2b282fcbc817e5a38e3d55cd7
          command:
            - bash
            - -euc
            - |
              git init -q /work/source
              cd /work/source
              git fetch --depth=1 https://github.com/ai-dynamo/dynamo.git "$SOURCE_SHA"
              git checkout --detach FETCH_HEAD
              test "$(git rev-parse HEAD)" = "$SOURCE_SHA"
              bash .github/scripts/dgdr-aks-guest.sh
          env:
            - name: HOME
              value: /work
            - name: TMPDIR
              value: /work
            - name: KUBECONFIG
              value: /guest/config
            - name: SOURCE_SHA
              value: {{ required "sourceSHA is required" .Values.sourceSHA | quote }}
            - name: OPERATOR_IMAGE_REPOSITORY
              value: {{ required "operatorImageRepository is required" .Values.operatorImageRepository | quote }}
            - name: OPERATOR_TAG
              value: {{ required "operatorTag is required" .Values.operatorTag | quote }}
            - name: PLANNER_IMAGE
              value: {{ required "plannerImage is required" .Values.plannerImage | quote }}
          securityContext:
            allowPrivilegeEscalation: false
            readOnlyRootFilesystem: true
            capabilities:
              drop: [ALL]
          resources:
            requests:
              cpu: 250m
              memory: 512Mi
            limits:
              memory: 2Gi
          volumeMounts:
            - name: guest
              mountPath: /guest
              readOnly: true
            - name: platform
              mountPath: /platform
              readOnly: true
            - name: work
              mountPath: /work
      volumes:
        - name: guest
          secret:
            secretName: {{ .Release.Name }}-kubeconfig
            defaultMode: 0440
        - name: platform
          projected:
            sources:
              {{- range until (int .Values.platformChartParts) }}
              - configMap:
                  name: {{ $.Release.Name }}-platform-{{ printf "%02d" . }}
                  items:
                    - key: archive
                      path: {{ printf "%02d" . | quote }}
              {{- end }}
        - name: work
          emptyDir: {}
