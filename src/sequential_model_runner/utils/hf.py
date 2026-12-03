from huggingface_hub import hf_hub_download


def hf_download(repo_id, filename, revision=None, token=None):
    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        token=token,
    )