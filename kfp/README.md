# Kubeflow Pipelines On OrbStack

This project uses Kubeflow Pipelines standalone on OrbStack Kubernetes.

Install KFP:

```bash
make kfp-install
```

Open the KFP UI:

```bash
make kfp-ui
```

Then visit:

```text
http://127.0.0.1:8080
```

Compile the pipeline:

```bash
make kfp-compile
```

The compiled pipeline is written to:

```text
kfp/compiled/support_ticket_pipeline.yaml
```

Upload that YAML in the KFP UI. The pipeline runs the project image and executes
the same DVC workflow used locally, then applies Feast definitions and
materializes features into Redis.

Before running the pipeline, deploy the local platform and build the image:

```bash
make docker-build
make k8s-deploy
```
