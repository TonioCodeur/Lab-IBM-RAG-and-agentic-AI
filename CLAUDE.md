# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

This repository is currently empty. It is set up as a lab/workspace for the IBM-certified course on **RAG (Retrieval-Augmented Generation) and Agentic AI**, specifically the chapter covering **LangChain and prompt engineering**.

No code, dependency manifest, or project structure exists yet. There are no build, lint, or test commands to document because nothing has been added to the repository.

## Guidance for future work here

- This is expected to become a Python-based project working with LangChain (RAG pipelines, agents, prompt engineering exercises tied to the IBM course material).
- When the first real files are added (source code, notebooks, requirements/pyproject, etc.), update this CLAUDE.md with:
  - The actual dependency/environment setup (e.g. `pip install -r requirements.txt`, virtualenv/conda usage).
  - Commands to run notebooks, scripts, or tests once they exist.
  - The architecture of the RAG/agentic pipelines once there is more than one file involved (e.g. how retrievers, vector stores, chains, and agents are wired together).
- Do not assume a specific framework beyond LangChain until confirmed by actual files in the repo — check for `requirements.txt`, `pyproject.toml`, or notebook imports before making assumptions.
