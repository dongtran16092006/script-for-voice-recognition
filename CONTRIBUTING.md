# Contributing Guidelines

Thank you for contributing to this project!  
Please follow the workflow below to ensure clean and efficient collaboration across our multinational team.

---

## Workflow (Clone → Pull → Branch → Commit → Push → PR)

### 1. Clone the repository (first time only)
```bash
git clone https://github.com/dongtran16092006/script-for-voice-recognition.git
cd script-for-voice-recognition
```

### 2. Always pull the latest code before starting any work
```bash
git pull origin main
```

### 3. Create your own branch for each task (never work directly on main)
```bash
git checkout -b feature/<task-name>
```
**Examples:**
- feature/voice-processing  
- fix/audio-input-bug  
- refactor/model-pipeline  

### 4. Make your changes and commit them
```bash
git add .
git commit -m "Describe your change in English"
```
**Good commit messages:**
- Add noise suppression module  
- Fix audio recording crash  
- Refactor preprocessing logic  

### 5. Push your branch to GitHub
```bash
git push -u origin feature/<task-name>
```

### 6. Create a Pull Request (PR)
1. Open the GitHub repository  
2. Go to **Pull Requests**  
3. Click **New Pull Request**  
4. Set **base = main** and **compare = your branch**  
5. Add a clear English description  
6. Submit the PR for review  

A teammate must review and approve your PR before merging.

---

## Contributor Rules

-  Do **NOT** push directly to `main`  
-  One task → one branch  
-  One branch → one Pull Request  
-  Write commit messages, branch names, and PR descriptions **in English**  
-  Always pull the latest code before starting  
-  Resolve merge conflicts before submitting a PR  

---

## Thank You
Following these guidelines helps maintain a clean, stable, and contributor-friendly codebase for everyone across the project.
