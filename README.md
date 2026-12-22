# Mudita Meraki | Product & Policy Assistant

A Streamlit demo of retrieval-augmented generation (RAG) for a candle shop. All products, prices and policies are fictional training data. The app has no live order, inventory or refund access.

<img src="ui/Transparentlogo.png" width="290" alt="Mudita Meraki — candles with a tinge of art">

## Try the examples without an API key

1. On GitHub, choose **Code → Download ZIP**. Extract the ZIP to a short local folder on Windows, such as `C:\Meraki`.
2. Install 64-bit Python 3.14 with the `python` command available. Double-click **setup.bat** and wait for the setup to complete. Installation needs internet access.
3. Double-click **run_app.bat**. Keep the console open and use the local address it prints.
4. Open **Trace explorer** and choose **Q01 · Catalogue answer**. The first saved passage lists a 6 oz candle for USD 24. Then choose **Q16 · Missing information** to see how the assistant handles an order it cannot track.
5. Open **Source library** to inspect the six Markdown files and 25 passages. **Index unavailable** is expected before the first live setup. The saved examples and source viewer work independently of that index.

These examples are saved local replays of demo responses. Their IDs refer to local examples. Live Langfuse export is optional and disabled by default.

## Ask a live question with OpenRouter

1. Stop the app with **Ctrl+C** in its console. In File Explorer, enable file name extensions. Copy `.env.example` to `.env` in the same folder.
2. In that local copy, change `EMBEDDING_PROVIDER=openai` to `EMBEDDING_PROVIDER=openrouter`. Keep the key fields blank.
3. Double-click **Start_OpenRouter.bat**, enter your own [OpenRouter key](https://openrouter.ai/settings/keys) in the masked box and select **Start**. The launcher builds or reuses a local Chroma index.
4. Choose **Candle prices** and click **Ask**, then expand **Evidence**. Compare the answer with the product line in the catalogue. **Search only** skips answer generation.

The first indexing run sends the demo passages to OpenRouter. Search sends the question for embedding. Ask also sends the question and retrieved passages for generation. These actions use credits. Use synthetic questions and keep credentials private. Do not commit your local settings, database or reports.

## How it works

The diagram shows the path for a live question after ingestion.

```mermaid
flowchart LR
  Q[Question] --> V[Query embedding] --> C[Local Chroma search]
  C --> P[Top passages with source IDs]
  P --> A[Model answer] --> D[Citation check and evidence]
```

The app checks that cited source IDs were retrieved. Read the passage to verify that it supports the claim. Shorter bars in the passage ranking indicate closer vector matches. Distance does not measure answer confidence.

| File | Role |
| --- | --- |
| `app.py`, `visuals.py`, `ui/` | Streamlit interface, diagrams and branding |
| `ingest.py`, `knowledge/`, `data/source_manifest.csv` | Load, verify and split the six demo sources |
| `retrieval.py` | Embed passages, persist the Chroma index and search it |
| `pipeline.py`, `rag.py`, `prompts/system_prompt.txt` | Run retrieval, generate answers and check citations |
| `observability.py` | Optional Langfuse tracing |
| `evaluation/`, `test_*.py` | Synthetic questions, demo fixtures and automated checks |

## Run the offline tests

After setup, open PowerShell in this folder and run

```powershell
.\.venv\Scripts\python.exe -X utf8 -m unittest -q test_stage1 test_stage2 test_stage3 test_stage4 test_ui
```

The **Checks** tab in the app runs five live questions and uses provider credits.
