# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
apiVersion: v1
kind: Secret
metadata:
  name: {{ .Release.Name }}-kubeconfig
type: Opaque
data:
  config: {{ required "guestKubeconfig is required" .Values.guestKubeconfig | b64enc | quote }}
