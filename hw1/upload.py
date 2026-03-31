from huggingface_hub import HfApi

api = HfApi()
api.create_repo("your-username/model-name", exist_ok=True)
api.upload_folder(
    folder_path="/path/to/your/trained/model",
    repo_id="your-username/model-name"
)