# Insurance Compliance Agent — Drive-based class demo

## First-time setup (folder owner)
1. Extract the downloaded project ZIP once, on your computer. Upload the entire **Insurance_Agent_Demo** folder to Google Drive / My Drive. If a folder of that name already exists, back it up or rename it first; the new bundle includes new helper code.
2. Share the folder with your teammates (Viewer is sufficient for reading the demo resources). Do not make the folder public. Only grant edit access to trusted collaborators, because the notebook executes the shared Python code.
3. Open the included `Insurance_Agent_Drive_Colab.ipynb` in Google Colab. If needed, use File > Upload notebook and select the separate notebook file, then save a copy to Drive. Keep the project files in their folder.
4. Run Sections 1–3. The default path is `/content/drive/MyDrive/Insurance_Agent_Demo`. If you use another folder, change PROJECT_FOLDER in Section 1.
5. Run Section 4 for a review. Default example: LN-1013 / Summit Apartments, missing umbrella coverage (80% provisional). Try LN-1006 / Central Plaza or LN-1001 / Oakwood Apartments.

## Team members
1. Open the shared folder in Drive. Add a shortcut to My Drive if available; otherwise use the accessible shared-drive path (for example, /content/drive/Shareddrives/<drive name>/Insurance_Agent_Demo). If the shortcut is in a subfolder, adjust PROJECT_FOLDER. In Colab's Files panel, inspect the mounted folder to verify its actual path.
2. Open a personal copy of the notebook in Colab (File > Save a copy in Drive). Run Sections 1–3 and grant Drive access when prompted. Each person's Colab runtime, packages, memory and audit logs are separate; do not share API credentials.
3. For OpenAI mode, add a personal or individually authorized project key named OPENAI_API_KEY in Colab Secrets (key icon). Enable notebook access, set USE_LLM=True in Section 3, and run it. The API project associated with the key is billed; default USE_LLM=False incurs no OpenAI API calls.
4. Run Sections 4–9 as needed. To pick up changes to shared spreadsheets or code, restart the runtime and rerun Sections 1–3; do not change data while reviews or tests are running.

Colab's hosted runtime is temporary: installing dependencies and mounting Drive is necessary at the start of a fresh session. No recurring ZIP extraction, manual upload or embedded base64 is used.

## Layout
- `agent/`: orchestration, prompts, state, deterministic comparison, evidence extraction, audit, communications, permissions and tool gateway.
- `mcp_servers/`: three stdio MCP servers (LMS, lender requirements, documents), exposing seven read-only tools.
- `data/`: LMS.xlsx, Requirements.xlsx, and 14 text-based synthetic ACORD-labelled PDFs in loan folders. These are demo documents, not official ACORD templates or real policies.
- `demo_support.py`: startup and formatted report helpers, golden evaluation, adversarial tests, and VIP demo.
- `validate_demo.py`: standalone smoke and regression tests using genuine MCP and no paid API calls.
- `requirements.txt`: runtime packages.
- `Insurance_Agent_Drive_Colab.ipynb`: interactive notebook.

## Evaluation and limitations
The 15 outcome fixtures are not visible to the agent as tools or inputs. Separate no-LLM evaluation agents use the same Excel/PDF files. Adversarial tests attempt a cross-loan read at both policy and server layers and inject an instruction into a temporary copy of a noncompliant PDF. That copy never changes the shared evidence. The test should stop with an untrusted-instructions flag. Test results reflect the specific probes, not comprehensive adversarial robustness.

Local reproducibility: install requirements, then run `python /path/to/Insurance_Agent_Demo/validate_demo.py`. Logs are written to private temporary directories. Download relevant logs before Colab disconnects. Real user identity, external communication and approvals are simulated; there is no email-sending capability. Direct transport is available for troubleshooting, but MCP is the default for class demonstration. PDF extraction is designed for the supplied synthetic text-based form layout, not arbitrary scans or actual insurance workflows. The fixed review date is for these fixtures only.

The notebook startup and all downstream cells were tested in a local environment using a simulated Drive mount; real Google authorization and live OpenAI responses need to be verified by each user in Colab.
