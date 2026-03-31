import gradio as gr
import pandas as pd
from huggingface_hub import HfApi, login
import os
from datetime import datetime

# --- CONFIGURATION ---
HF_USERNAME = "olessard"  # <--- REPLACE THIS
# Ensure these match exactly what you put in your Backend script!
REQUESTS_DATASET = f"{HF_USERNAME}/rl-leaderboard-requests" 
RESULTS_DATASET = f"{HF_USERNAME}/rl-leaderboard-results"
HF_TOKEN = os.environ.get("HF_TOKEN")

# Authenticate
login(token=HF_TOKEN)
api = HfApi()

def get_leaderboard():
    """
    Fetches the latest results from the Results Dataset and sorts them.
    """
    try:
        # Load the CSV directly from the dataset repository
        df = pd.read_csv(f"hf://datasets/{RESULTS_DATASET}/results.csv")
        
        # Sort by reward (High to Low)
        # Check if 'mean_reward' exists to avoid crashing on empty initial datasets
        if 'mean_reward' in df.columns:
            df = df.sort_values(by="mean_reward", ascending=False)
            
        return df
    except Exception as e:
        # Return an empty dataframe if file not found or error
        return pd.DataFrame(columns=["model_id", "mean_reward", "run_time", "status"])

def get_submissions():
    """
    Fetches the submitted models (requests) from the Requests Dataset.
    """
    try:
        df = pd.read_csv(f"hf://datasets/{REQUESTS_DATASET}/requests.csv")
        # Sort by created_at (newest first)
        if 'created_at' in df.columns:
            df = df.sort_values(by="created_at", ascending=False)
        return df
    except Exception as e:
        # Return an empty dataframe if file not found or error
        return pd.DataFrame(columns=["model_id", "status", "created_at"])

def submit_model(model_id):
    """
    Adds a new model to the Requests Dataset queue.
    """
    if not model_id or "/" not in model_id:
        return "Error: Please enter a valid Model ID (e.g., username/repo-name)."

    try:
        # 1. Fetch current requests
        try:
            requests_df = pd.read_csv(f"hf://datasets/{REQUESTS_DATASET}/requests.csv")
        except:
            requests_df = pd.DataFrame(columns=["model_id", "status", "created_at"])

        # 2. Check for duplicates (optional: prevent spamming same model)
        if model_id in requests_df["model_id"].values:
            return f"Model '{model_id}' is already in the queue or evaluated."

        # 3. Append new request
        new_row = pd.DataFrame({
            "model_id": [model_id],
            "status": ["Pending"],
            "created_at": [datetime.now().strftime("%Y-%m-%d %H:%M:%S")]
        })
        
        updated_df = pd.concat([requests_df, new_row], ignore_index=True)

        # 4. Save and Upload back to Hub
        updated_df.to_csv("requests.csv", index=False)
        api.upload_file(
            path_or_fileobj="requests.csv",
            path_in_repo="requests.csv",
            repo_id=REQUESTS_DATASET,
            repo_type="dataset"
        )
        
        return f"Success! '{model_id}' has been added to the evaluation queue."

    except Exception as e:
        return f"Submission failed: {str(e)}"

# --- BUILD THE UI ---
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🏆 RL Agent Leaderboard")
    gr.Markdown(
        """
        Welcome to the reinforcement learning evaluation leaderboard. 

        **Step 1:** Train your GRP agent using your grp_model.py model.

        **Step 2:** Push your model to the Hub.
        ```
        grp_model.py
        .hydra/config.yaml
        miniGRP.pth
        ```

        **Step 3:** Submit your Model ID below to be evaluated on `SimpleEnv`.
        """
    )
    
    with gr.Tab("Leaderboard"):
        refresh_btn = gr.Button("🔄 Refresh Results")
        leaderboard_table = gr.DataFrame(
            headers=["model_id", "mean_reward", "run_time", "status"],
            datatype=["str", "number", "number", "str"],
            interactive=False,
            label="Current Rankings"
        )
        
        # Load leaderboard on launch
        demo.load(get_leaderboard, inputs=None, outputs=leaderboard_table)
        # Allow manual refresh
        refresh_btn.click(get_leaderboard, inputs=None, outputs=leaderboard_table)

    with gr.Tab("Submitted Models"):
        refresh_submissions_btn = gr.Button("🔄 Refresh Submissions")
        submissions_table = gr.DataFrame(
            headers=["model_id", "status", "created_at"],
            datatype=["str", "str", "str"],
            interactive=False,
            label="Submitted Models in Queue"
        )
        
        # Load submissions on launch
        demo.load(get_submissions, inputs=None, outputs=submissions_table)
        # Allow manual refresh
        refresh_submissions_btn.click(get_submissions, inputs=None, outputs=submissions_table)

    with gr.Tab("Submit Model"):
        with gr.Row():
            model_input = gr.Textbox(
                label="Hugging Face Model ID", 
                placeholder="username/my-grp-agent"
            )
            submit_btn = gr.Button("Submit for Evaluation", variant="primary")
        
        submission_status = gr.Textbox(label="Status")
        
        submit_btn.click(
            submit_model, 
            inputs=model_input, 
            outputs=submission_status
        )

demo.launch()
