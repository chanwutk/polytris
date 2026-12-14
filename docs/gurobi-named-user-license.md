# Installing a Gurobi named-user academic licence inside the running container

The default licence is a Web License Service (WLS) licence, `~/.gurobi/gurobi.lic` on the host, mounted read-only at
`/opt/gurobi/gurobi.lic`. A WLS licence renews its 5-minute token inside whatever solve is running when 90% of the token's life has passed. The
renewal takes about 200 ms, so a 0.1 s pruning solve can end with no solution. A named-user academic licence is checked
locally and makes no network calls during solves. These steps install one inside the `polyis` container on one server.

> **Result, 2026-12-13, ace, Gurobi 13.0.1: this does not work.** Activation succeeds, but using the licence
> fails with `License is not valid in a container environment`. Gurobi detects the container (grbprobe reports a
> `CONTAINERID`) and refuses the named-user licence, even with host networking. Stay on WLS. The steps are kept as a
> record of what was tried; the activated file is at `~/.config/gurobi/gurobi.lic` on ace's host and is unused.

## Before you start

- **Gurobi's support:** Gurobi says academic named-user licences are not supported in Docker, and it enforces this
  (see the result above).
- **Host ID:** inside our containers Gurobi computes a host ID that differs from the host's own. Measured on ace on
  2026-12-13, it is the same in the compose container (`docker exec`) and in a throwaway
  `docker run --network host polyis-polyis`. So the key must be activated **inside a container**, and the licence file
  then works only inside containers on that server, never on the host.
- **One activation per server:** each server (ace, bombe, manchester) needs its own key from the
  [Gurobi User Portal](https://portal.gurobi.com/iam/licenses/request) (Academic Named-User License). Each key can be
  activated once.
- **Campus network:** `grbgetkey` checks that the request comes from a university network. Run it on the server
  (on the Berkeley network), not through a proxy.
- **Secrets:** never print, commit, or paste the licence file or the key.

## Steps

1. Open a shell in the running container:

   ```bash
   docker exec -it polyis bash
   ```

2. Check the host ID that the key will be bound to. Compare only whether it changes between containers; don't share
   it:

   ```bash
   /opt/gurobi1301/linux64/bin/grbprobe
   ```

3. Activate the key. When `grbgetkey` asks where to store the licence, give `/root/.config/gurobi`, not the default
   `/opt/gurobi`. `/opt/gurobi/gurobi.lic` is the read-only WLS mount. `/root/.config` is the host's `~/.config`, so the
   file survives when the container is recreated.

   ```bash
   mkdir -p /root/.config/gurobi
   /opt/gurobi1301/linux64/bin/grbgetkey <your-key>
   ```

   It writes `/root/.config/gurobi/gurobi.lic`, which is `~/.config/gurobi/gurobi.lic` on the host.

4. Check that Gurobi uses it. `GRB_LICENSE_FILE` takes precedence over `/opt/gurobi/gurobi.lic`:

   ```bash
   GRB_LICENSE_FILE=/root/.config/gurobi/gurobi.lic python -c "import gurobipy as gp; gp.Model()"
   ```

   It should print an academic-licence line with an expiry date, and no WLS lines. A `HostID mismatch` (error 10009)
   or `No Gurobi license found` means the key cannot be used in this container: stay on WLS.

5. Run the work with the named-user licence, one of two ways:

   - **One command:** `docker exec -e GRB_LICENSE_FILE=/root/.config/gurobi/gurobi.lic polyis <command>`
   - **Every command:** add `GRB_LICENSE_FILE=/root/.config/gurobi/gurobi.lic` under `environment:` in
     `docker-compose.yml`, then recreate the container with `docker compose up -d`. Recreating stops anything running
     in it.

   Throwaway containers, such as `experiments/measurements_gpu/profiling_all.sh`, need the file mounted in its place:
   change `-v "$HOME/.gurobi/gurobi.lic:/opt/gurobi/gurobi.lic:ro"` to
   `-v "$HOME/.config/gurobi/gurobi.lic:/opt/gurobi/gurobi.lic:ro"`.

## Undoing it

Drop `GRB_LICENSE_FILE` (or the mount change), and Gurobi falls back to the WLS licence at `/opt/gurobi/gurobi.lic`. The
named-user file can stay where it is.
