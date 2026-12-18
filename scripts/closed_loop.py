#!/usr/bin/env python3
"""Closed loop of the acados Opti-Pessi MPC on a LIP plant, for tuning config.yaml before Gazebo.

The MPC side is a port of AcadosLeggedController::mpcThreadLoop: gait clock of GaitPlanner, node 0 duration fixed to
the time left of the step (MpcSolver::setFirstStepDuration), warm start of setWarmStart / resetWarmStart, heading blend
and path heading, local target, ghost obstacle slots of toSlots, next step duration = clamp(u_1.dt). The solver re-solves
every --solve-period seconds of simulated time from the state of the plant, as the MPC thread does from the estimate.

The plant is the continuous LIP the OCP discretizes: CoM flow about the CoP of the stance pair, yaw driven by the
tangential force split of the applied input. It is what the WBC tracks in Gazebo, with perfect tracking: a run that
fails here fails in Gazebo too, one that passes still has to be checked there.

Scenarios: the four of opti_pessi_interface/scripts/opti_pessi_scenario.py (benchmark S1-S4, every distance x10),
the ones used in Gazebo, robot starting at the origin facing +x.

Usage (acados python env, ACADOS_SOURCE_DIR and LD_LIBRARY_PATH set as for model_gen.py):
  python3 closed_loop.py --config ../config/go2/config.yaml --build [--scenarios 1 2 3 4] [--plot DIR]
  --build regenerates and compiles the solver of --config into --code-dir (default /tmp/acados_closed_loop/<name>),
  without it the solver already in --code-dir is loaded.
  --set section.key=value overrides config.yaml (e.g. --set limits.dt_min=0.16); weights and limits need --build.
"""

import argparse
import copy
import math
import os
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SCALE = 10.0
# goal, obstacle start, movement, speed [m/s] (opti_pessi_scenario.py SCENARIOS)
SCENARIOS = {
    1: dict(name="static", goal=(1.0, 0.0), obstacle=(0.1, 1.0), movement="straight", speed=0.0),
    2: dict(name="patrol", goal=(2.0, 0.2), obstacle=(1.0, 1.0), movement="patrol", speed=0.45),
    3: dict(name="circle", goal=(1.0, 0.2), obstacle=(0.3, 0.15), movement="circle", speed=0.375),
    4: dict(name="antagonist", goal=(1.0, 0.2), obstacle=(0.3, 0.1), movement="antagonist", speed=0.45),
    # not in Gazebo: obstacle standing on the straight way, half way
    5: dict(name="blocking", goal=(1.0, 0.0), obstacle=(0.5, 0.02), movement="straight", speed=0.0),
}
PATROL_LENGTH = 2.0 * SCALE
GHOST = 15.0          # toSlots: unused obstacle slots
FALL_DIST = 0.35      # m, CoM this far from the middle of the stance pair: the robot falls


class Cfg:
    def __init__(self, d):
        for k, v in d.items():
            setattr(self, k, Cfg(v) if isinstance(v, dict) else v)


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# Feet {LF=0, RF=1, LH=2, RH=3}, as GaitPlanner.hpp
class Gait:
    PAIRS = ((1, 2), (0, 3))

    def __init__(self, off_x, off_y, T):
        self.off = np.array([[off_x, off_y], [off_x, -off_y], [-off_x, off_y], [-off_x, -off_y]])
        self.T, self.t, self.stance, self.index = T, 0.0, 1, 0

    def stance_pair(self):
        return self.PAIRS[self.stance]

    def swing_pair(self):
        return self.PAIRS[1 - self.stance]

    def param_pair(self, k):
        return self.PAIRS[(1 - self.stance + k) % 2]

    def hip_params(self, k):
        a, b = self.param_pair(k)
        return [*self.off[a], *self.off[b]]

    def time_left(self):
        return max(self.T - self.t, 0.0)

    def advance(self, dt):
        self.t += dt
        if self.t < self.T:
            return False
        self.t, self.stance, self.index = 0.0, 1 - self.stance, self.index + 1
        return True


class Obstacle:
    def __init__(self, sc):
        self.movement, self.speed = sc["movement"], sc["speed"]
        self.goal = np.array(sc["goal"]) * SCALE
        self.start = np.array(sc["obstacle"]) * SCALE
        self.pos = self.start.copy()
        self.dir = np.array([0.0, -1.0])
        d = self.pos - self.goal
        self.orbit_r, self.phase = np.hypot(*d), math.atan2(d[1], d[0])

    def step(self, dt, robot):
        if self.movement == "straight":
            self.pos += self.dir * self.speed * dt
        elif self.movement == "patrol":
            if self.pos[1] < self.start[1] - PATROL_LENGTH:
                self.dir = np.abs(self.dir)
            elif self.pos[1] > self.start[1]:
                self.dir = -np.abs(self.dir)
            self.pos += self.dir * self.speed * dt
        elif self.movement == "circle":
            self.phase += self.speed / self.orbit_r * dt
            self.pos = self.goal + self.orbit_r * np.array([math.cos(self.phase), math.sin(self.phase)])
        elif self.movement == "antagonist":
            v = robot - self.pos
            n = np.hypot(*v)
            if n > 1e-12:
                self.pos += v / n * self.speed * dt


def build_solver(cfg_dict, code_dir, build):
    from lipm_model import create_lipm_ocp
    from gait_planner import GaitPlanner
    cfg = Cfg(cfg_dict)
    gp = GaitPlanner(off_x=cfg.robot.off_x, off_y=cfg.robot.off_y, steps_per_phase=cfg.simulation.step_per_phase)
    X = np.zeros(11)
    X[0:2], X[2] = cfg.robot.x_init, cfg.robot.theta_init
    hips = gp.compute_hip_positions(X[0:3], gp.get_gait_horizon(0, cfg.simulation.N_horizon)[0])
    X[6:10] = hips
    os.makedirs(code_dir, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(code_dir)   # acados writes its build files in the working directory
    try:
        return create_lipm_ocp(cfg=cfg, N=cfg.simulation.N_horizon, c_target=cfg.simulation.c_target,
                               theta_target=cfg.simulation.theta_target, x_init=np.concatenate([X, X]),
                               export_dir=code_dir, build=build)
    finally:
        os.chdir(cwd)


class ClosedLoop:
    def __init__(self, solver, cfg_dict, args):
        self.s, self.c, self.args = solver, Cfg(cfg_dict), args
        c = self.c
        self.N, self.NO = c.simulation.N_horizon, c.obstacles.N_OBS_MAX
        self.nub = 8 + 3 * self.NO
        self.w = math.sqrt(c.robot.g / c.robot.h_com)
        self.dt_min, self.dt_max = c.limits.dt_min / c.simulation.step_per_phase, c.limits.dt_max / c.simulation.step_per_phase
        self.T_nom = (c.limits.dt_min + c.limits.dt_max) / (2.0 * c.simulation.step_per_phase)
        self.lbu0 = np.array(solver.ocp.constraints.lbu, dtype=float)
        self.ubu0 = np.array(solver.ocp.constraints.ubu, dtype=float)
        self.d_near, self.d_far = c.heading.blend_dist
        self.human = c.obstacle_types.human

    # --- MPC (port of mpcThreadLoop) ---
    def reset_warm_start(self, x0):
        u = np.zeros(2 * self.nub)
        u[7] = u[self.nub + 7] = self.dt_max
        self.x_prev = [np.array(x0) for _ in range(self.N + 1)]
        self.u_prev = [u.copy() for _ in range(self.N)]

    def set_warm_start(self, x0, gait, obstacles):
        shift = 1 if gait.index != self.last_step_index else 0
        self.last_step_index = gait.index
        x_guess = np.array(x0)
        for k in range(self.N):
            x_prev = self.x_prev[min(k + shift, self.N)]
            u_prev = self.u_prev[min(k + shift, self.N - 1)]
            off = gait.hip_params(k)
            u = np.zeros(2 * self.nub)
            x_guess = x_prev.copy()
            for br in range(2):
                ix, iu = 11 * br, self.nub * br
                c = x_prev[ix:ix + 2]
                ct, st = math.cos(x_prev[ix + 2]), math.sin(x_prev[ix + 2])
                hips = np.array([c[0] + ct * off[0] - st * off[1], c[1] + st * off[0] + ct * off[1],
                                 c[0] + ct * off[2] - st * off[3], c[1] + st * off[2] + ct * off[3]])
                u[iu:iu + 4] = hips
                u[iu + 4] = 0.5
                u[iu + 7] = max(gait.time_left(), 1e-3) if k == 0 else u_prev[iu + 7]
                for i, (ox, oy, _, _) in enumerate(obstacles):
                    cands = [c, hips[0:2], hips[2:4]]
                    d = [np.hypot(ox - p[0], oy - p[1]) for p in cands]
                    j = int(np.argmin(d))
                    pt, n = cands[j], d[j] + 1e-5
                    ax, ay = (ox - pt[0]) / n, (oy - pt[1]) / n
                    u[iu + 8 + 3 * i:iu + 11 + 3 * i] = [ax, ay, -(ax * (pt[0] + ox) / 2 + ay * (pt[1] + oy) / 2)]
                x_guess[ix + 10] = u_prev[iu + 7]
            if k == 0:
                u[0:8] = u[self.nub:self.nub + 8]
            else:
                self.s.set(k, "x", x_guess)
            self.s.set(k, "u", u)
        self.s.set(self.N, "x", x_guess)

    def solve(self, x0, gait, obstacles, goal):
        s, c = self.s, self.c
        s.set(0, "lbx", x0)
        s.set(0, "ubx", x0)
        slots = list(obstacles) + [(GHOST + 2.0 * i, GHOST, 0.0, 0.0) for i in range(len(obstacles), self.NO)]
        gx, gy, theta_goal = goal
        dist_now = math.hypot(gx - x0[0], gy - x0[1])
        bearing = math.atan2(gy - x0[1], gx - x0[0])
        theta_path = wrap(bearing + math.pi) if abs(wrap(bearing - x0[2])) > math.pi / 2 else bearing
        w_path = c.heading.path_weight if dist_now > self.d_near else 0.0
        for k in range(self.N + 1):
            p = gait.hip_params(k)
            for o in slots:
                p += list(o)
            xp = x0 if k == 0 else self.x_prev[k]
            s_align, theta_ref = 1.0 - w_path, theta_path
            if self.args.goal_yaw:
                x = min(max((math.hypot(gx - xp[0], gy - xp[1]) - self.d_near) / (self.d_far - self.d_near), 0.0), 1.0)
                b = x * x * (3.0 - 2.0 * x)
                s_align = b * (1.0 - w_path)
                theta_ref = theta_path + (1.0 - b) * wrap(theta_goal - theta_path)
            p += [s_align, theta_ref]
            s.set(k, "p", np.array(p))
        T = max(gait.time_left(), 1e-3)
        lbu, ubu = self.lbu0.copy(), self.ubu0.copy()
        nb = 4 + 3 * self.NO
        lbu[3] = ubu[3] = lbu[3 + nb] = ubu[3 + nb] = T
        s.constraints_set(0, "lbu", lbu)
        s.constraints_set(0, "ubu", ubu)

        lx, ly = gx, gy
        if dist_now > c.simulation.max_lookahead:
            lx = x0[0] + (gx - x0[0]) / dist_now * c.simulation.max_lookahead
            ly = x0[1] + (gy - x0[1]) / dist_now * c.simulation.max_lookahead
        yref = np.zeros(38)
        yref[[0, 17]], yref[[1, 18]] = lx, ly
        yref_e = np.zeros(16)
        yref_e[[0, 6]], yref_e[[1, 7]] = lx, ly
        for k in range(self.N):
            s.cost_set(k, "yref", yref)
        s.cost_set(self.N, "yref", yref_e)

        self.set_warm_start(x0, gait, slots)
        status = s.solve()
        t_solve = s.get_stats("time_tot")
        if status not in (0, 2):
            self.reset_warm_start(x0)
            return status, t_solve, None
        self.x_prev = [s.get(k, "x") for k in range(self.N + 1)]
        self.u_prev = [s.get(k, "u") for k in range(self.N)]
        return status, t_solve, [u.copy() for u in self.u_prev]

    # --- closed loop ---
    def run(self, sc_id):
        c, a = self.c, self.args
        sc = SCENARIOS[sc_id]
        obs = Obstacle(sc)
        goal = (sc["goal"][0] * SCALE, sc["goal"][1] * SCALE, 0.0)
        gait = Gait(c.robot.off_x, c.robot.off_y, self.T_nom)
        m, g, Iz, w = c.robot.m, c.robot.g, c.robot.Iz, self.w

        com, dcom, th, dth = np.zeros(2), np.zeros(2), 0.0, 0.0
        R = lambda t: np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        feet = np.array([com + R(th) @ o for o in gait.off])
        swing_start = feet.copy()

        def measure():
            x = np.zeros(22)
            st = gait.stance_pair()
            x[0:2], x[2], x[3:5], x[5] = com, th, dcom, dth
            x[6:8], x[8:10] = feet[st[0]], feet[st[1]]
            x[11:22] = x[0:11]
            return x

        self.reset_warm_start(measure())
        self.last_step_index = gait.index
        latest_u, solve_step, next_T = None, 0, self.T_nom
        log = dict(t=[], com=[], th=[], dcom=[], obs=[], dt=[], stat=[], tsolve=[], reach=[], fric=[], vloc=[], dth=[])
        steps, swings = [], []
        dt_sim, t, t_next_solve = a.tick, 0.0, 0.0
        n_fail = n_maxit = 0
        pending = []          # (t_available, u_sol, step) with --delay
        outcome, t_goal = "timeout", None

        while t < a.sim_time:
            # MPC
            if t >= t_next_solve - 1e-9:
                x0 = measure()
                active = [(obs.pos[0], obs.pos[1], self.human.radius, self.human.y_dot_max)]
                st, ts, usol = self.solve(x0, gait, active, goal)
                log["stat"].append(st)
                log["tsolve"].append(ts)
                n_fail += st not in (0, 2)
                n_maxit += st == 2
                if usol is not None:
                    pending.append((t + a.delay, usol, gait.index))
                t_next_solve = t + a.solve_period
            while pending and pending[0][0] <= t + 1e-9:
                _, latest_u, solve_step = pending.pop(0)
                next_T = min(max(latest_u[1][7], c.limits.dt_min), c.limits.dt_max)
            if latest_u is None:
                t += dt_sim
                continue

            offset = max(gait.index - solve_step, 0)
            u = latest_u[min(offset, self.N - 1)]
            st, sw = gait.stance_pair(), gait.swing_pair()
            p0, p1 = feet[st[0]], feet[st[1]]
            alpha, beta, gamma = u[4], u[5], u[6]
            cop = p0 + alpha * (p1 - p0)

            # yaw torque of the tangential forces (model of lipm_model.compute_dynamic)
            F = m * w * w * (com - cop)
            f0, f1 = np.array([beta * F[0], gamma * F[1]]), np.array([(1 - beta) * F[0], (1 - gamma) * F[1]])
            tau = ((p0[0] - com[0]) * f0[1] - (p0[1] - com[1]) * f0[0]) + ((p1[0] - com[0]) * f1[1] - (p1[1] - com[1]) * f1[0])
            fn0, fn1 = (1 - alpha) * m * g, alpha * m * g
            fric = max(np.hypot(*f0) / max(fn0, 1e-6), np.hypot(*f1) / max(fn1, 1e-6))

            # exact LIP flow over the tick, CoP held
            ch, sh = math.cosh(w * dt_sim), math.sinh(w * dt_sim)
            com, dcom = cop + ch * (com - cop) + sh / w * dcom, w * sh * (com - cop) + ch * dcom
            th += dth * dt_sim
            dth += tau / Iz * dt_sim
            t += dt_sim
            obs.step(dt_sim, com)

            # swing feet: on the foothold of the applied input at touchdown
            target = (u[0:2], u[2:4])
            if gait.advance(dt_sim):
                for j, f in enumerate(sw):
                    feet[f] = target[j]
                    swings.append(np.hypot(*(feet[f] - swing_start[f])) / gait.T)
                steps.append(gait.T)
                gait.T = next_T
                for f in gait.swing_pair():
                    swing_start[f] = feet[f].copy()

            # metrics
            hips = [com + R(th) @ gait.off[f] for f in gait.stance_pair()]
            reach = max(np.hypot(*(feet[f] - h)) for f, h in zip(gait.stance_pair(), hips))
            vloc = R(th).T @ dcom
            log["t"].append(t); log["com"].append(com.copy()); log["th"].append(th); log["dcom"].append(dcom.copy())
            log["obs"].append(obs.pos.copy()); log["reach"].append(reach); log["fric"].append(fric)
            log["vloc"].append(vloc); log["dth"].append(dth)

            mid = 0.5 * (feet[gait.stance_pair()[0]] + feet[gait.stance_pair()[1]])
            if np.hypot(*(com - mid)) > FALL_DIST or not np.all(np.isfinite(com)):
                outcome = "fall"
                break
            if math.hypot(goal[0] - com[0], goal[1] - com[1]) < c.simulation.goal_tolerance:
                outcome, t_goal = "goal", t
                break

        # clearance: obstacle disk to the body rectangle (corners of the OCP, off_x x off_y)
        com_a, th_a, obs_a = np.array(log["com"]), np.array(log["th"]), np.array(log["obs"])
        clear = np.inf
        ox, oy = c.robot.off_x, c.robot.off_y
        for p, tt, o in zip(com_a, th_a, obs_a):
            d = R(tt).T @ (o - p)
            dx, dy = max(abs(d[0]) - ox, 0.0), max(abs(d[1]) - oy, 0.0)
            clear = min(clear, math.hypot(dx, dy) - self.human.radius)
        vl = np.abs(np.array(log["vloc"]))
        ts = np.array(log["tsolve"]) * 1e3
        steps = np.array(steps) if steps else np.array([np.nan])
        return dict(
            id=sc_id, name=sc["name"], outcome=outcome, t_goal=t_goal, t_end=t,
            dist=math.hypot(goal[0] - com[0], goal[1] - com[1]), clear=clear,
            fails=n_fail, maxit=n_maxit, solves=len(ts), ts_mean=ts.mean(), ts_p95=np.percentile(ts, 95),
            vx=vl[:, 0].max(), vy=vl[:, 1].max(), dth=np.abs(log["dth"]).max(), reach=max(log["reach"]),
            fric=np.percentile(log["fric"], 99), swing=max(swings) if swings else 0.0,
            dt_mean=np.nanmean(steps), dt_at_min=np.mean(steps <= c.limits.dt_min + 1e-3), nsteps=len(steps),
            log=log, goal=goal)


def print_table(res):
    h = (f"{'scen':<14}{'outcome':<8}{'t_goal':>7}{'dist':>6}{'clear':>7}{'fail':>5}{'maxit':>6}{'solve':>6}{'p95':>6}"
         f"{'vx':>6}{'vy':>6}{'dth':>6}{'reach':>7}{'fric99':>7}{'vswing':>7}{'dt':>6}{'@min':>6}")
    print(h)
    print("-" * len(h))
    for r in res:
        tg = f"{r['t_goal']:.1f}" if r["t_goal"] is not None else "-"
        print(f"{str(r['id']) + ' ' + r['name']:<14}{r['outcome']:<8}{tg:>7}{r['dist']:>6.2f}{r['clear']:>7.2f}"
              f"{r['fails']:>5d}{r['maxit']:>6d}{r['ts_mean']:>6.1f}{r['ts_p95']:>6.1f}{r['vx']:>6.2f}{r['vy']:>6.2f}"
              f"{r['dth']:>6.2f}{r['reach']:>7.3f}{r['fric']:>7.2f}{r['swing']:>7.2f}{r['dt_mean']:>6.3f}{r['dt_at_min']:>6.2f}")


def plot(res, out, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    fig, axes = plt.subplots(1, len(res), figsize=(5 * len(res), 5), squeeze=False)
    for ax, r in zip(axes[0], res):
        com, o = np.array(r["log"]["com"]), np.array(r["log"]["obs"])
        ax.plot(com[:, 0], com[:, 1], color="#2a9d8f", lw=2, label="CoM")
        ax.plot(o[:, 0], o[:, 1], color="#e76f51", lw=2, label="obstacle")
        ax.add_patch(plt.Circle(o[-1], 0.2, color="#e76f51", alpha=0.4))
        ax.plot(*r["goal"][:2], "v", color="#264653", ms=10)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.4)
        ax.set_title(f"S{r['id']} {r['name']}: {r['outcome']}")
    axes[0][0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    path = os.path.join(out, f"{title}.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def override(cfg, sets):
    cfg = copy.deepcopy(cfg)
    for s in sets:
        key, val = s.split("=", 1)
        d = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            d = d[p]
        d[parts[-1]] = yaml.safe_load(val)
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--config", default=os.path.join(here, "..", "config", "config.yaml"))
    ap.add_argument("--set", action="append", default=[], help="section.key=value override")
    ap.add_argument("--code-dir", default=None)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--scenarios", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--sim-time", type=float, default=60.0)
    ap.add_argument("--tick", type=float, default=0.0025, help="plant step [s] (400 Hz controller)")
    ap.add_argument("--solve-period", type=float, default=0.02, help="simulated time between two solves [s]")
    ap.add_argument("--delay", type=float, default=0.0, help="simulated solve latency [s]")
    ap.add_argument("--no-goal-yaw", dest="goal_yaw", action="store_false")
    ap.add_argument("--plot", default=None, help="folder of the path figures")
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()

    with open(a.config) as f:
        cfg = override(yaml.safe_load(f), a.set)
    code_dir = a.code_dir or os.path.join("/tmp/acados_closed_loop", a.tag)
    t0 = time.time()
    solver = build_solver(cfg, os.path.abspath(code_dir), a.build)
    print(f"solver {'built' if a.build else 'loaded'} in {time.time() - t0:.1f} s ({code_dir})")
    cl = ClosedLoop(solver, cfg, a)
    res = [cl.run(i) for i in a.scenarios]
    print(f"\n[{a.tag}] {os.path.relpath(a.config)} {' '.join(a.set)}")
    print_table(res)
    if a.plot:
        print("figure:", plot(res, a.plot, a.tag))


if __name__ == "__main__":
    main()
