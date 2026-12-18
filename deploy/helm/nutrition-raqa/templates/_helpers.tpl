{{- define "raqa.name" -}}{{ .Release.Name }}-{{ .Chart.Name }}{{- end -}}
{{- define "raqa.labels" -}}
app.kubernetes.io/name: {{ .Chart.Name }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}
