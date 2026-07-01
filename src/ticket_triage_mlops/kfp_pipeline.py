# mypy: disable-error-code="attr-defined, untyped-decorator"
from pathlib import Path

from kfp import compiler, dsl
from ticket_triage_mlops.paths import KFP_DIR, ensure_project_dirs

DEFAULT_PIPELINE_PATH = KFP_DIR / "compiled" / "support_ticket_pipeline.yaml"


@dsl.container_component
def dvc_repro_component() -> dsl.ContainerSpec:
    return dsl.ContainerSpec(
        image="support-ticket-mlops-api:latest",
        command=["/bin/sh", "-c"],
        args=[
            "export MLFLOW_TRACKING_URI="
            "http://mlflow.support-ticket-mlops.svc.cluster.local:5000 && "
            "export MLFLOW_S3_ENDPOINT_URL="
            "http://minio.support-ticket-mlops.svc.cluster.local:9000 && "
            "export REDIS_CONNECTION_STRING="
            "redis.support-ticket-mlops.svc.cluster.local:6379 && "
            "export AWS_ACCESS_KEY_ID=minioadmin && "
            "export AWS_SECRET_ACCESS_KEY=minioadmin && "
            "export AWS_DEFAULT_REGION=us-east-1 && "
            "python -m dvc repro && "
            "cd feature_repo && "
            "feast apply && "
            "feast materialize-incremental $(date -u +%Y-%m-%dT%H:%M:%S)",
        ],
    )


@dsl.pipeline(
    name="support-ticket-triage",
    description="Reproduce the support ticket triage workflow with DVC and materialize Feast.",
)
def support_ticket_pipeline() -> None:
    dvc_repro_component()


def compile_pipeline(output_path: Path = DEFAULT_PIPELINE_PATH) -> Path:
    ensure_project_dirs()
    compiler.Compiler().compile(
        pipeline_func=support_ticket_pipeline,
        package_path=str(output_path),
    )
    return output_path


def main() -> None:
    output_path = compile_pipeline()
    print(f"Compiled pipeline to {output_path}")


if __name__ == "__main__":
    main()
