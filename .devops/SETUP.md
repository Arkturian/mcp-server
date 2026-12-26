# Setup Checklist

1. **Copy templates** – Use `scripts/setup-devops.sh` from the starter pack to install `.devops/` and `.github/workflows/` into your project.
2. **Install dependencies** – Ensure the target project can run `npm run build` successfully.
3. **No GitHub secrets** – The deploy needs none. Do not add `DEPLOY_*` again (#5382).
4. **Hub setup** – Unit, socket, sudoers, deploy key and `mcp-server.conf` live in `agentos-betrieb` (`arkturian/README.md`).
5. **Validate CI** – Push to `dev` and confirm `dev.yml` runs successfully.
6. **Test release** – Open a release PR `dev` → `main` and merge it (`main` carries merge commits, so `release.sh` cannot fast-forward). The push to `main` builds a release under `/opt/mcp-server/releases/<commit>` on the hub, without SSH keys or secrets in GitHub (#5382, see `docs/INSTANZ.md`).
