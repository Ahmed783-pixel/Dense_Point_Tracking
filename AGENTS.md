# Brev CV-v4 workspace

Edit project files directly in the SSH workspace. The same files are mounted at
/workspace/Project inside robotics-cv-v4. Run Python, tests and GPU commands
inside that existing container. From the project root on the VM, use:

- `./cv python /opt/cv4/check.py`
- `./cv python -m pytest` if the project has tests and pytest is installed
- `./cv nvidia-smi`

For shell pipelines use `./cv bash -lc '...'`. Inside the container already,
run commands directly. Use relative paths for project files. Keep secrets
out of source files and logs. Report missing inputs before training.
