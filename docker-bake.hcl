variable "REGISTRY" {
    default = "docker.io"
}

variable "REGISTRY_USER" {
    default = "ashleykza"
}

variable "APP" {
    default = "runpod-worker-inswapper"
}

variable "RELEASE" {
    default = "7.1.1"
}

variable "UV_VERSION" {
    default = "0.13.15"
}

variable "CUDA_VERSION" {
    default = "12.4.1"
}

target "default" {
    dockerfile = "Dockerfile"
    tags = ["${REGISTRY}/${REGISTRY_USER}/${APP}:${RELEASE}"]
    annotations = [
        "org.opencontainers.image.description=Runpod Serverless worker for face swapping using FaceFusion swapper models and insightface detection",
    ]
    args = {
        RELEASE = "${RELEASE}"
        CUDA_VERSION = "${CUDA_VERSION}"
        UV_VERSION = "${UV_VERSION}"
    }
}
