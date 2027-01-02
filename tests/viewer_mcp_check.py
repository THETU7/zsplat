"""Integration check against an exposed zsplat_viewer window with --mcp-port."""

import argparse
import base64
import csv
import http.client
import json
import math
from pathlib import Path
import struct
import tempfile
import time


class Client:
    def __init__(self, port):
        self.port = port
        self.version = "2025-11-25"
        self.request_id = 0

    def request(self, message=None, *, method="POST", origin=None, host=None):
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "MCP-Protocol-Version": self.version,
        }
        if origin is not None:
            headers["Origin"] = origin
        if host is not None:
            headers["Host"] = host
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            connection.request(
                method, "/mcp", json.dumps(message) if message else None, headers
            )
            response = connection.getresponse()
            body = response.read()
            return response.status, json.loads(body) if body else None
        finally:
            connection.close()

    def rpc(self, method, **params):
        self.request_id += 1
        status, response = self.request(
            dict(jsonrpc="2.0", id=self.request_id, method=method, params=params)
        )
        assert status == 200 and response["id"] == self.request_id, response
        assert "error" not in response, response
        return response["result"]

    def call(self, name, *, error=None, **arguments):
        result = self.rpc("tools/call", name=name, arguments=arguments)
        data = result["structuredContent"]
        if error:
            assert result["isError"] and data["error"]["code"] == error, data
        else:
            assert not result["isError"], data
        return data

    def capture(self):
        result = self.rpc("tools/call", name="viewport.capture")
        assert not result["isError"], result
        data = result["structuredContent"]
        image, = (item for item in result["content"] if item["type"] == "image")
        assert image["mimeType"] == "image/png"
        png = base64.b64decode(image["data"], validate=True)
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        assert struct.unpack(">II", png[16:24]) == (data["width"], data["height"])
        return data, png


def wait_for_task(client, task_id, phase):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        task = client.call("training.get_status", task_id=task_id)
        assert task["task_id"] == task_id, task
        if task["phase"] == phase:
            return task
        assert task["phase"] != "failed", task
        time.sleep(0.1)
    raise AssertionError(f"Timed out waiting for {phase}: {task}")


def check_evaluation(client, state, corrected):
    evaluation = state["evaluation"]
    assert evaluation == client.call("viewer.get_state")["training"]["evaluation"]
    assert evaluation["iteration"] == state["training_iteration"]
    assert evaluation["views"] == state["held_out"] > 0
    assert evaluation["corrected"] is corrected
    for metric in ("psnr", "ssim"):
        raw = evaluation["raw_" + metric]
        assert math.isfinite(evaluation[metric]) and math.isfinite(raw)
        if not corrected:
            assert evaluation[metric] == raw
    if state["benchmark"]:
        with Path(state["artifacts"]["views"]).open(newline="") as stream:
            rows = [
                r for r in csv.DictReader(stream)
                if int(r["step"]) == evaluation["iteration"]
            ]
        assert len(rows) == evaluation["views"]
        metrics = ["psnr", "ssim"]
        if corrected:
            metrics.extend(["raw_psnr", "raw_ssim"])
            assert all(r[key] == r["nearest_" + key] for r in rows
                       for key in ("psnr", "ssim"))
            assert any(r["psnr"] != r["raw_psnr"] for r in rows)
            with Path(state["artifacts"]["curve"]).open(newline="") as stream:
                summary = list(csv.DictReader(stream))[-1]
            assert int(summary["step"]) == evaluation["iteration"]
        for metric in metrics:
            mean = sum(float(r[metric]) for r in rows) / len(rows)
            assert math.isclose(evaluation[metric], mean, rel_tol=1e-5, abs_tol=1e-6)
            if corrected:
                assert math.isclose(float(summary[metric]), mean, rel_tol=1e-7)


def check_projection(client):
    command = "camera.set_projection"
    client.call(command, model="unknown", error="invalid_argument")
    client.call(command, model="pinhole", vertical_extent=2, error="invalid_argument")
    for extent in (0, -1, 1e20):
        client.call(command, model="orthographic", vertical_extent=extent,
                    error="invalid_argument")
    start = client.call("viewer.get_state")["camera"]
    assert start["model"] == "pinhole"
    lens = [420, 445, 310, 218]
    client.call(command, model="pinhole", lens=lens, radial=[0] * 4, error="invalid_argument")
    calibrated = client.call(command, model="pinhole", lens=lens)["camera"]
    k = calibrated["intrinsics"]
    assert [k[name] for name in ("fx", "fy", "cx", "cy")] == lens
    assert client.call("camera.set_standard_view", view="front")["camera"]["intrinsics"] == k
    client.call("camera.frame_model")
    w, h = k["width"], k["height"]
    for model in ("opencv", "fisheye", "thin_prism_fisheye", "equirectangular"):
        args = {} if model == "equirectangular" else dict(lens=[324, 324, w / 2, h / 2])
        active = client.call(command, model=model, **args)["camera"]
        depth = active["pivot"][2] + active["translation"][2]
        expected = depth * (math.pi if model == "equirectangular" else h / 324)
        ortho = client.call(command, model="orthographic")["camera"]
        assert math.isclose(ortho["intrinsics"]["vertical_extent"], expected, rel_tol=1e-5)
        client.call(command, model="pinhole")
        client.call("camera.frame_model")
    ortho = client.call(command, model="orthographic", vertical_extent=4)["camera"]
    assert ortho["model"] == "orthographic" and ortho["pivot"] == start["pivot"]
    k = ortho["intrinsics"]
    assert math.isclose(k["vertical_extent"], 4, rel_tol=1e-5)
    assert k["sx"] == k["sy"] and "fx" not in k
    zoom = client.call("camera.zoom", factor=0.5)["camera"]
    assert math.isclose(zoom["intrinsics"]["vertical_extent"], 2, rel_tol=1e-5)
    assert zoom["translation"] == ortho["translation"]
    client.call("camera.set_standard_view", view="unknown", error="invalid_argument")
    rotations = set()
    for view in ("front", "back", "left", "right", "top", "bottom", "isometric"):
        current = client.call("camera.set_standard_view", view=view)["camera"]
        assert current["model"] == "orthographic"
        rotations.add(tuple(current["rotation_wxyz"]))
    assert len(rotations) == 7
    client.capture()
    client.call("viewport.pick", x=0.5, y=0.5)
    client.call("camera.set_standard_view", view="front")
    client.call(command, model="orthographic", vertical_extent=1e-7)
    assert client.call(command, model="pinhole")["camera"]["model"] == "pinhole"
    zoom = client.call("camera.zoom", factor=2)["camera"]
    assert zoom["translation"][2] > -zoom["pivot"][2]
    client.call(command, model="orthographic")
    client.call(command, model="pinhole")
    client.call("camera.frame_model")


def check_lenses(client, distance):
    command = "camera.set_projection"
    k = client.call("viewer.get_state")["camera"]["intrinsics"]
    w, h = k["width"], k["height"]
    lens = [w / 2, h / 2, w / 2, h / 2]
    for args in (dict(model="fisheye", lens=[3e38, 3e38, 0, 0]),
                 dict(model="fisheye", lens=[0, 0, 0, 0]),
                 dict(model="fisheye", radial=[0] * 4),
                 dict(model="opencv", lens=lens, radial=[0, 0, 0, 1]),
                 dict(model="equirectangular", lens=lens),
                 dict(model="opencv", lens=lens, prism=[0, 0])):
        client.call(command, error="invalid_argument", **args)
    assert client.call("viewer.get_state")["camera"]["model"] == "pinhole"
    for model in ("fisheye", "equirectangular", "opencv", "thin_prism_fisheye"):
        camera = client.call(command, model=model)["camera"]
        assert camera["model"] == model
        theta = math.atan2(1, distance)
        if model == "equirectangular":
            x = 0.5 + theta / math.tau
        else:
            args = dict(lens=lens, radial=[0.1, 0, 0, 0])
            if model == "thin_prism_fisheye":
                args.update(prism=[0.001, 0], tangential=[0, 0])
            camera = client.call(command, model=model, **args)["camera"]
            assert math.isclose(camera["intrinsics"]["radial"][0], 0.1, rel_tol=1e-6)
            q = 1 / distance if model == "opencv" else theta
            x = 0.5 + 0.5 * (q * (1 + 0.1 * q**2) + args.get("prism", [0])[0] * q**2)
        radial = model != "opencv"
        assert camera["depth_metric"] == ("ray_distance" if radial else "camera_z")
        for scale in (0.5, 1):
            client.call("viewport.set_rendering", render_scale=scale)
            client.capture()
            hit = client.call("viewport.pick", x=x, y=0.5)
            assert hit["hit"], (model, hit)
            depth = math.hypot(1, distance) if radial else distance
            assert math.isclose(hit["depth"], depth, rel_tol=1e-5)
            assert math.dist(hit["position"], [1, 0, 0]) < 6 * depth / (min(w, h) * scale)
    client.call(command, model="pinhole")


def check_pivot(client):
    # A hidden viewport has no draw loop to advance a glide.
    if not client.call("viewer.get_state")["viewport_exposed"]:
        result = client.call("camera.set_pivot", position=[1, 0, 0])
        assert result["applied"] and not result["camera"]["centering"]
        assert result["camera"]["pivot"] == [1, 0, 0]
        client.call("camera.frame_model")

    # A symmetric pair gives a known off-axis target and an empty center.
    fields = ("x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 "
              "rot_0 rot_1 rot_2 rot_3").split()
    def load_row(path, positions):
        with path.open("wb") as out:
            out.write(b"ply\nformat binary_little_endian 1.0\n")
            out.write(f"element vertex {len(positions)}\n".encode())
            for name in fields:
                out.write(f"property float {name}\n".encode())
            out.write(b"end_header\n")
            for x in positions:
                out.write(struct.pack("<14f", x, 0, 0, 0, 0, 0, 9, -2, -2, -2, 1, 0, 0, 0))
        client.call("scene.open_ply", path=str(path))
        return client.call("viewer.get_state")["rendering"]

    with tempfile.TemporaryDirectory() as directory:
        # Two outliers must not stretch the initial depth palette. The model
        # framing and the clipping planes still cover the entire cloud.
        row = load_row(Path(directory) / "row.ply", [-500, *range(-50, 51), 500])
        assert row["depth_min"] == 1 and row["depth_max"] == 50
        pair = load_row(Path(directory) / "pair.ply", (-1, 1))
        assert pair["depth_min"] == 1 and math.isclose(pair["depth_max"], 1.0001, abs_tol=1e-6)

    pick, center = "viewport.pick", "camera.set_pivot"
    for invalid in ({}, {"x": 0}, {"position": [1, 2]}, {"position": [1, "2", 3]},
                    {"position": [1, 2, 3], "x": 0}, {"position": [1e100, 2, 3]}):
        client.call(center, error="invalid_argument", **invalid)
    for tool in (pick, center):
        for x, y in ((-1, 0), (0, 1)):
            client.call(tool, x=x, y=y, error="invalid_argument")

    for scale in (1, 0.5):
        client.call("viewport.set_rendering", render_scale=scale)
        frame, _ = client.capture()
        original = client.call("viewer.get_state")["camera"]
        assert not client.call(pick, x=0.5, y=0.5)["hit"]
        miss = client.call(center, x=0.5, y=0.5)
        assert not miss["applied"] and miss["camera"] == original
        k = original["intrinsics"]
        distance = original["translation"][2]
        point = dict(x=(k["cx"] + k["fx"] / distance) / k["width"], y=0.5)
        hit = client.call(pick, **point)
        assert hit["hit"] and hit["frame_id"] >= frame["frame_id"]
        assert math.isclose(hit["depth"], distance)
        assert math.dist(hit["position"], [1, 0, 0]) <= distance / (k["fx"] * scale)
        # Each isolated splat should be picked at its center depth in every mode.
        images = set()
        for mode in ("depth", "normal", "alpha", "rgb"):
            client.call("viewport.set_rendering", mode=mode)
            frame, png = client.capture()
            images.add(png)
            sample = client.call(pick, **point)
            assert sample["hit"] and sample["frame_id"] >= frame["frame_id"]
            assert sample["position"] == hit["position"] and sample["depth"] == hit["depth"]
            assert client.call("viewer.get_state")["camera"] == original
        assert len(images) == 4
        moved = client.call(center, animate=False, **point)
        camera = moved["camera"]
        assert moved["applied"] and not camera["centering"]
        assert camera["pivot"] == hit["position"]
        assert camera["rotation_wxyz"] == original["rotation_wxyz"]
        assert math.isclose(camera["translation"][2], distance)
        assert math.isclose(camera["translation"][0], -hit["position"][0])
        assert client.call("camera.frame_model")["camera"] == original

    client.call("viewport.set_rendering", render_scale=1)
    check_lenses(client, distance)
    target = [1, 0, 0]
    assert client.call(center, position=target)["camera"]["centering"]
    deadline = time.monotonic() + 3
    while (camera := client.call("viewer.get_state")["camera"])["centering"]:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    assert camera["pivot"] == target
    camera = client.call("camera.orbit", yaw_degrees=30, pitch_degrees=10)["camera"]
    # R * [1, 0, 0] + t must stay on the optical axis at the same distance.
    w, x, y, z = camera["rotation_wxyz"]
    tx, ty, tz = camera["translation"]
    view = [1 - 2 * (y*y + z*z) + tx, 2 * (x*y + w*z) + ty, 2 * (x*z - w*y) + tz]
    assert math.dist(view, [0, 0, distance]) < 1e-5
    for command, args in (("camera.orbit", dict(yaw_degrees=4, pitch_degrees=6)),
                          ("camera.pan", dict(dx_pixels=2, dy_pixels=3)),
                          ("camera.zoom", dict(factor=0.9))):
        client.call("camera.frame_model")
        assert client.call(center, position=target)["camera"]["centering"]
        assert not client.call(command, **args)["camera"]["centering"]
    assert client.call("camera.frame_model")["camera"] == original


def check_language(client):
    before = client.call("viewer.get_state")
    try:
        for language in ("zh_CN", "en", "system"):
            result = client.call("viewer.set_language", language=language)
            assert result["language"] == language
            assert result["effective_language"] in ("zh_CN", "en")
            if language != "system":
                assert result["effective_language"] == language
            client.call("viewer.set_language", language="unknown", error="invalid_argument")
            after = client.call("viewer.get_state")
            for key, value in result.items():
                assert after[key] == value
            for key in ("model_path", "inspector", "rendering", "training_panel"):
                assert before.get(key) == after.get(key)
            for key in ("camera_id", "translation", "rotation_wxyz", "pivot", "centering"):
                assert before["camera"][key] == after["camera"][key]
    finally:
        client.call("viewer.set_language", language=before["language"])


def check_training(client, scene, images, output):
    output.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="viewer-mcp-", dir=output))
    args = dict(scene_path=str(scene), images_path=str(images), publish_every=5)

    def start(name, steps, **extra):
        return client.call(
            "training.start", output_path=str(output / name), steps=steps, **args, **extra
        )["task_id"]

    panel = "viewer.set_training_panel"
    assert not client.call(panel, visible=False)["visible"]
    assert client.call(panel, visible=True)["visible"]
    client.call(panel, section="missing", visible=True, error="invalid_argument")
    for expanded in (True, False):
        client.call(panel, section="advanced", visible=expanded)
        state = client.call("viewer.get_state")["training_panel"]
        assert state["sections"]["advanced"] == expanded

    edit = "training.set_parameters"
    client.call(edit, checkpoint_path="")
    client.call("scene.open_path", path=str(scene))
    dataset = client.call("viewer.get_state")["training_panel"]["dataset"]
    assert dataset["scene_path"] == str(scene)
    if (scene / "images").is_dir() and not dataset["output_path"]:
        assert dataset["images_path"] == str(scene / "images")
    defaults = client.call(edit, preset="mrnf", total_steps=30000, reset="all")["parameters"]
    assert defaults["steps"] == 30000
    scale = client.call(edit, losses="log_scale=0.0001")["parameters"]
    assert scale["losses"] == "log_scale=0.0001"
    assert client.call("viewer.get_state")["training_panel"]["parameters"] == scale
    radius = client.call(edit, losses="log_radius=0.0001")["parameters"]
    assert radius["losses"] == "log_radius=0.0001"
    assert client.call("viewer.get_state")["training_panel"]["parameters"] == radius
    client.call(edit, losses="log_radius=.01,log_scale=.01", error="invalid_argument")
    exp = client.call(edit, steps=400, losses="preset,dc=0")["parameters"]
    assert exp["steps"] == 400 and abs(exp["exposure"] - 0.001) < 1e-8
    exp = client.call(edit, losses="preset,exposure=0", reset="steps")["parameters"]
    assert exp["exposure"] == 0 and exp["steps"] == 30000
    assert exp["exposure_mode"] == "off"
    client.call(edit, exposure_mode="unknown", error="invalid_argument")
    client.call(edit, exposure_mode="ppisp", grid_start=2, error="invalid_argument")
    for mode in ("simple", "ppisp", "exposure_correction", "off"):
        params = client.call(edit, exposure_mode=mode)["parameters"]
        assert params["exposure_mode"] == mode
        assert (params["exposure"] > 0) == (mode == "simple")
        if mode == "exposure_correction":
            assert params["grid_start"] == 1000
            assert client.call(edit, grid_start=3)["parameters"]["grid_start"] == 3
    client.call(edit, losses="")
    assert defaults["max_gaussians"] == 5000000
    custom = client.call(edit, max_gaussians=600000, total_steps=3000,
                         means_lr=0.00012, densify_interval=40)["parameters"]
    assert custom["steps"] == 3000
    assert custom["max_gaussians"] == 600000 and custom["grow_until"] == 2750
    assert custom["sh_dc_lr"] != defaults["sh_dc_lr"]
    client.call(edit, min_opacity=0.2, max_gaussians=100, error="invalid_argument")
    assert client.call("viewer.get_state")["training_panel"]["parameters"] == custom
    check_language(client)
    reset = client.call(edit, reset="max_gaussians")["parameters"]
    assert reset["max_gaussians"] == 5000000 and reset["densify_interval"] == 40
    client.call(edit, preset="legacy", reset="all")
    client.call("training.start", **args, output_path=str(output / "invalid-rate"),
                means_lr=-0.1, error="invalid_argument")
    first = start("train", 40, mip_variance=0.1, smooth_3d=True,
                  compact_sh=True, sparse_sh=True, compact_adam=True,
                  density_policy="topk", abs_gradient=True, max_gaussians=650000,
                  sh_interval=0, densify_interval=0, dssim_weight=0.3, means_lr=0.00012)
    complete = wait_for_task(client, first, "complete")
    assert complete["evaluation"] is None
    history = client.call("training.get_loss_history")
    assert complete["steps_per_second"] > 0 and complete["eta_seconds"] is None
    assert complete["max_gaussians"] == 650000
    parameters = complete["parameters"]
    assert abs(parameters["means_lr"] - 0.00012) < 1e-10
    assert parameters["densify_interval"] == 0 and complete["active_sh_degree"] == 3
    assert abs(parameters["dssim_weight"] - 0.3) < 1e-6
    assert history["task_id"] == first
    assert history["samples"][-1] == [40, complete["loss"]]
    assert complete["stop_the_pop_binning"]
    assert complete["density_policy"] == "topk" and complete["abs_gradient"]
    assert complete["compact_sh"] and complete["sparse_sh"] and complete["compact_adam"]
    assert complete["smooth_3d"] and abs(complete["mip_variance"] - 0.1) < 1e-6
    assert complete["training_iteration"] == complete["displayed_model_iteration"] == 40
    for artifact in complete["artifacts"].values():
        assert Path(artifact).stat().st_size > 0
    final_camera = client.call("viewer.get_state")["camera"]
    for mode in ("normal", "alpha", "depth", "rgb"):
        client.call("viewport.set_rendering", mode=mode)
        assert client.capture()[0]["model_iteration"] == 40
        assert client.call("viewer.get_state")["camera"] == final_camera

    client.call("scene.open_path", path=str(output / "train"))
    restored = client.call("viewer.get_state")["training_panel"]
    assert restored["dataset"] == dict(scene_path=str(scene), images_path=str(images),
        output_path=str(output / "train"), checkpoint_path=complete["artifacts"]["training_checkpoint"])
    assert restored["parameters"]["steps"] == 1000
    linked = client.call("training.link_dataset", output_path=str(output / "train"),
                         scene_path=str(scene), images_path=str(images))
    assert linked["dataset"] == restored["dataset"]
    resumed = start("resume", 10, checkpoint_path=complete["artifacts"]["training_checkpoint"])
    complete = wait_for_task(client, resumed, "complete")
    history = client.call("training.get_loss_history")
    assert complete["parameters"] == parameters and complete["max_gaussians"] == 650000
    assert client.call("viewer.get_state")["training_panel"]["parameters"]["max_gaussians"] == 650000
    assert history["task_id"] == resumed
    assert history["samples"][-1] == [50, complete["loss"]]
    assert complete["stop_the_pop_binning"]
    assert complete["density_policy"] == "topk" and complete["abs_gradient"]
    assert complete["compact_sh"] and complete["sparse_sh"] and complete["compact_adam"]
    assert complete["smooth_3d"] and abs(complete["mip_variance"] - 0.1) < 1e-6
    assert complete["training_iteration"] == complete["displayed_model_iteration"] == 50
    assert client.call("training.get_status", task_id=first)["training_iteration"] == 40

    mapped = start("mapped", 2, density_policy="mrnf", position_noise=True, max_gaussians=58000)
    state = wait_for_task(client, mapped, "complete")
    assert state["density_policy"] == "mrnf" and state["position_noise"]
    assert state["max_gaussians"] == 58000 and state["exchanged"] == 0
    assert state["training_views"] == state["retired"] == 0
    client.call("training.start", **args, output_path=str(output / "bad-adam"),
                compact_adam=True, error="invalid_argument")
    client.call("training.start", **args, output_path=str(output / "bad-sh"),
                sparse_sh=True, error="invalid_argument")
    client.call("training.start", **args, output_path=str(output / "bad-memory"),
                refine_mib=-1, error="invalid_argument")
    limited = start("limited", 1, preset="igs+", total_steps=8, max_gaussians=58000,
                    refine_mib=1)
    state = wait_for_task(client, limited, "complete")
    last = state["last_refine"]
    assert state["refine_mib"] == 1 and last["append_limit"] == "budget"
    assert last["requested_append"] > last["appended"] == 0
    assert last["capacity"] >= state["gaussians"] and last["row_bytes"] == 728
    igs = start("igs", 2, preset="igs+", total_steps=8, max_gaussians=58000)
    state = wait_for_task(client, igs, "complete")
    assert state["igs_budget"] and state["preset"] == state["density_policy"] == "igs+"
    assert state["igs_target"] == state["gaussians"] and state["igs_recovery"]
    assert state["edge_fallback"] + state["uniform_fallback"] <= state["split"]
    resumed = start("igs-resume", 2, checkpoint_path=state["artifacts"]["training_checkpoint"])
    state = wait_for_task(client, resumed, "complete")
    assert state["igs_target"] == state["gaussians"] == 58000
    mcmc = start("mcmc", 2, preset="mcmc", mcmc_sampling="opacity", total_steps=8,
                 position_noise=False, max_gaussians=58000)
    state = wait_for_task(client, mcmc, "complete")
    assert state["mcmc_sampling"] == "opacity" and not state["position_noise"]
    assert state["appended"] > 0 and state["relocated"] == state["refilled"]
    resumed = start("mcmc-resume", 1, checkpoint_path=state["artifacts"]["training_checkpoint"])
    state = wait_for_task(client, resumed, "complete")
    assert state["mcmc_sampling"] == "opacity" and not state["position_noise"]
    client.call("training.start", **args, output_path=str(output / "bad-loss"),
                losses="depth=-1", error="invalid_argument")
    fp32 = start("fp32", 1, preset="mrnf", compact_sh=False, max_gaussians=58000)
    state = wait_for_task(client, fp32, "complete")
    assert not state["compact_sh"] and not state["sparse_sh"]
    assert state["loss_weights"]["log_scale"] == 0
    assert 0 <= state["loss_weights"]["log_radius"] <= .0001
    planned = start("planned", 2, preset="mrnf", total_steps=8, max_gaussians=58000,
                    losses="preset,dc=0,log_radius=.00005", benchmark=True, seed=17)
    state = wait_for_task(client, planned, "complete")
    assert state["preset"] == state["density_policy"] == "mrnf"
    assert state["compact_sh"] and state["sparse_sh"] and not state["compact_adam"]
    assert state["benchmark"] and state["seed"] == 17
    check_evaluation(client, state, corrected=False)
    for key in ("split", "views", "curve", "refine"):
        assert Path(state["artifacts"][key]).stat().st_size > 0
    split = Path(state["artifacts"]["split"]).read_text().splitlines()[1:]
    held = {int(row.split("\t")[1]) for row in split if row.startswith("test\t")}
    assert len(held) == state["held_out"] == (len(split) + 7) // 8
    assert state["training_views"] == len(split) - len(held)
    assert state["image_id"] not in held
    assert (output / "planned" / "2" / f"{min(held)}.rgb").is_file()
    assert state["total_steps"] == 8 and state["active_sh_degree"] == 2
    resumed = start("planned-resume", 6, checkpoint_path=state["artifacts"]["training_checkpoint"])
    final = wait_for_task(client, resumed, "complete")
    assert final["compact_sh"] and final["sparse_sh"] and not final["compact_adam"]
    assert final["loss_weights"] == state["loss_weights"]
    assert abs(final["loss_weights"]["log_radius"] - .00005) < 1e-9
    assert final["loss_terms"]["log_radius"] > 0
    assert final["loss_weights"]["depth"] > 0 and final["loss_weights"]["dc"] == 0
    assert final["scale_weight"] == 0 and state["scale_weight"] > 0
    assert final["seed"] == 17 and final["held_out"] == len(held)
    assert final["image_id"] not in held and final["exposure_gain"] > 0
    assert abs(sum(final["loss_terms"].values()) - final["loss"]) < 1e-6
    assert final["training_iteration"] == final["total_steps"] == 8
    assert final["training_views"] == state["training_views"] > 1
    assert final["learning_rates"]["means"] < state["learning_rates"]["means"]
    assert abs(final["learning_rates"]["opacity"] - 0.0075) < 1e-6
    automatic = client.call("training.start", **args, output_path=str(output / "auto"),
                            preset="vanilla", total_steps=4, losses="exposure=.002")
    result = wait_for_task(client, automatic["task_id"], "complete")
    assert result["training_iteration"] == 4
    assert abs(result["loss_weights"]["exposure"] - .002) < 1e-8
    assert result["exposure_mode"] == "simple"
    for mode in ("ppisp", "exposure_correction"):
        kwargs = {"grid_start": 2} if mode == "exposure_correction" else {}
        learned = start(mode, 4, exposure_mode=mode, losses="exposure=.001", **kwargs)
        saved = wait_for_task(client, learned, "complete")
        assert saved["exposure_mode"] == mode
        assert saved["loss_weights"]["exposure"] == 0
        if mode == "exposure_correction":
            check_evaluation(client, saved, corrected=True)
        checkpoint = saved["artifacts"]["training_checkpoint"]
        client.call("training.start", **args, checkpoint_path=checkpoint,
                    output_path=str(output / "invalid"), exposure_mode="off",
                    error="invalid_argument")
        resumed = start(mode + "-resume", 1, checkpoint_path=checkpoint)
        result = wait_for_task(client, resumed, "complete")
        assert result["training_iteration"] == 5 and result["exposure_mode"] == mode
        assert result["grid_active"] == (mode == "exposure_correction")
        if mode == "exposure_correction":
            check_evaluation(client, result, corrected=True)
        panel = client.call("viewer.get_state")["training_panel"]["parameters"]
        assert panel["exposure_mode"] == mode
        assert panel["grid_start"] == result["grid_start"] == kwargs.get("grid_start", 1000)
    benchmark = start("corrected", 4, preset="vanilla", total_steps=4, benchmark=True,
                      exposure_mode="exposure_correction", grid_start=2)
    evaluated = wait_for_task(client, benchmark, "complete")
    check_evaluation(client, evaluated, corrected=True)
    disabled = start("disabled", 1, stop_the_pop_binning=False)
    state = wait_for_task(client, disabled, "complete")
    assert not state["stop_the_pop_binning"] and state["evaluation"] is None
    previous = client.call("training.get_status", task_id=benchmark)
    assert previous["evaluation"] == evaluated["evaluation"]

    cancelled = start("cancel", 100000)
    blocked = client.call("scene.open_ply", path=str(output / "unused.ply"),
                          error="operation_failed")
    assert "during training" in blocked["error"]["message"]
    # Use the long cancellation run for live preview checks. Short runs may
    # already have completed before the client can submit the next command.
    language = client.call("viewer.get_state")["language"]
    try:
        client.call("viewport.set_rendering", mode="depth")
        alternate = "en" if language == "zh_CN" else "zh_CN"
        client.call("viewer.set_language", language=alternate)
        deadline = time.monotonic() + 90
        while True:
            live = client.call("training.get_status", task_id=cancelled)
            assert live["phase"] in ("loading", "running"), live
            if live["displayed_model_iteration"]:
                break
            assert time.monotonic() < deadline, live
            time.sleep(0.05)
        preview = client.call("viewer.get_state")
        assert preview["language"] == alternate and preview["rendering"]["mode"] == "depth"
        for model, mode in (("orthographic", "depth"), ("fisheye", "normal"),
                            ("equirectangular", "rgb"), ("opencv", "alpha"),
                            ("thin_prism_fisheye", "normal"), ("pinhole", "normal")):
            assert client.call("camera.set_projection", model=model)["camera"]["model"] == model
            client.call("viewport.set_rendering", mode=mode)
            frame, _ = client.capture()
            assert frame["model_iteration"] >= live["displayed_model_iteration"]
            sample = client.call("viewport.pick", x=0.5, y=0.5)
            assert sample["frame_id"] >= frame["frame_id"]
    finally:
        stopping = client.call("training.stop", task_id=cancelled)
        client.call("viewer.set_language", language=language)
        client.call("viewport.set_rendering", mode="rgb")
    assert stopping["stop_requested"]
    stopped = wait_for_task(client, cancelled, "stopped")
    assert "artifacts" not in stopped

    invalid = client.call(
        "training.start", scene_path=str(output / "missing"),
        images_path=str(images), output_path=str(output / "failed"), steps=1,
    )["task_id"]
    failed = wait_for_task(client, invalid, "failed")
    client.call("training.open_output", task_id=invalid, error="invalid_argument")
    assert client.call("training.get_loss_history") == {"task_id": invalid, "samples": []}
    assert failed["failure_reason"] and "artifacts" not in failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("ply", type=Path)
    parser.add_argument("sparse", type=Path)
    parser.add_argument(
        "--training", nargs=3, type=Path, metavar=("SCENE", "IMAGES", "OUTPUT")
    )
    args = parser.parse_args()

    client = Client(args.port)
    init = client.rpc(
        "initialize", protocolVersion=client.version, capabilities={},
        clientInfo=dict(name="zsplat viewer integration check", version="1"),
    )
    assert init["serverInfo"]["name"] == "zsplat_viewer"
    client.version = init["protocolVersion"]
    assert client.request(dict(jsonrpc="2.0", method="notifications/initialized")) == (202, None)
    assert client.request(method="GET") == (405, None)
    assert client.request(method="GET", origin="https://invalid.example") == (403, None)
    assert client.request(method="GET", host="invalid.example") == (403, None)

    tools = {tool["name"] for tool in client.rpc("tools/list")["tools"]}
    assert {"scene.open_ply", "scene.open_colmap", "camera.list", "camera.jump_to",
            "camera.set_projection", "camera.set_standard_view",
            "camera.frame_model", "camera.orbit", "camera.pan", "camera.zoom",
            "viewer.get_state", "viewer.set_language", "viewport.set_guides",
            "viewport.capture", "viewport.pick", "camera.set_pivot",
            "viewport.set_rendering"} <= tools
    check_pivot(client)
    client.call("scene.open_ply", path=str(args.ply.resolve()))
    state = client.call("viewer.get_state")
    assert not state["workspace"]["welcome"] and state["mip_variance"] == 0
    assert state["workspace"]["recent"][0] == str(args.ply.resolve())
    performance = state["performance"]
    assert performance["fps"] >= 0
    used, total = performance["vram_used_bytes"], performance["vram_total_bytes"]
    if total is None:
        assert used is None
    else:
        assert total > 0 and 0 <= used <= total
    check_projection(client)
    workspace = "viewer.set_workspace"
    client.call(workspace, tool="unknown", error="invalid_argument")
    assert client.call(workspace, tool="pan", compass=False)["tool"] == "pan"
    assert client.call(workspace, focus=True)["focus"]
    assert client.call("viewer.get_state")["inspector"]["page"] == "hidden"
    restored = client.call(workspace, focus=False, tool="orbit", compass=True)
    assert not restored["focus"] and restored["compass"]
    assert client.call("viewer.get_state")["inspector"]["page"] == "rendering"
    client.call("viewport.set_mip_variance", mip_variance=-1, error="invalid_argument")
    client.call("viewport.set_mip_variance", mip_variance=0.1)
    assert abs(client.call("viewer.get_state")["mip_variance"] - 0.1) < 1e-6
    client.call("viewport.set_mip_variance", mip_variance=0)
    client.call("scene.open_path", path=str(args.sparse.resolve()))
    cameras = client.call("camera.list")["cameras"]
    camera_id = cameras[0]["camera_id"]
    client.call("camera.jump_to", camera_id=max(camera["camera_id"] for camera in cameras) + 1,
                error="invalid_argument")
    state = client.call("camera.jump_to", camera_id=camera_id)
    check_language(client)
    client.call("viewport.set_guides", visible=True)
    frame, with_guides = client.capture()
    assert frame["frame_id"] > state["frame_id"]
    assert frame["camera_id"] == camera_id and frame["model_iteration"] is None

    client.call("viewport.set_guides", visible=False)
    _, without_guides = client.capture()
    assert with_guides != without_guides
    panel = client.call("viewer.set_inspector", page="rendering",
                        filter=cameras[0]["name"].lower(), expanded=True)
    assert panel["page"] == "rendering" and panel["expanded"]
    assert cameras[0] in client.call("camera.list", filter=panel["filter"])["cameras"]
    client.call("viewer.set_inspector", filter="", expanded=False)
    assert not client.call("viewer.get_state")["inspector"]["expanded"]
    client.call("viewer.set_inspector", expanded=True)
    render = "viewport.set_rendering"
    initial = client.call("viewer.get_state")["rendering"]
    for invalid in ({"near_plane": 1, "far_plane": 0.5, "grid": True},
                    {"mode": "unknown"}, {"depth_statistic": "average"},
                    {"depth_colormap": "red"}, {"depth_min": -1},
                    {"mode": "depth", "depth_min": 2, "depth_max": 2},
                    {"depth_max": 1e8}, {"depth_auto": 1},
                    {"background": "red"}, {"sh_degree": 4}, {"render_scale": 0}):
        client.call(render, error="invalid_argument", **invalid)
    assert client.call("viewer.get_state")["rendering"] == initial
    assert initial["mode"] == "rgb"
    depth = client.call(render, mode="depth")
    assert not depth["depth_auto"] and depth["depth_statistic"] == "median"
    assert depth["depth_colormap"] == "palette"
    assert client.capture()[0]["camera_id"] == camera_id
    legacy = client.call(render, depth_auto=True, depth_colormap="turbo")
    assert legacy["depth_auto"] and legacy["depth_colormap"] == "turbo"
    assert client.capture()[0]["camera_id"] == camera_id
    manual = dict(depth_auto=False, depth_min=1, depth_max=12,
                  depth_statistic="expected", depth_colormap="gray")
    modified = client.call(render, **manual)
    assert modified == {**depth, **manual}
    assert client.call("viewer.get_state")["rendering"] == modified
    check_language(client)
    client.capture()
    normal = client.call(render, mode="normal")
    assert normal == {**modified, "mode": "normal"}
    assert client.call("viewer.get_state")["rendering"] == normal
    assert client.capture()[0]["camera_id"] == camera_id
    client.call(render, mode="rgb", **{key: initial[key] for key in manual})
    assert client.call("viewer.get_state")["rendering"] == initial
    client.call(render, model_visible=False, background="#152437")
    _, blank = client.capture()
    assert client.call(render, mode="alpha")["mode"] == "alpha"
    assert client.capture()[1] != blank
    client.call(render, mode="depth")
    assert client.capture()[1] == blank
    client.call(render, mode="normal")
    assert client.capture()[1] == blank
    client.call(render, mode="rgb", grid=True)
    assert client.call("viewer.get_state")["guides_visible"]
    current = client.call(render, grid=False, model_visible=True, sh_degree=0,
                          render_scale=0.5, near_plane=0.3, far_plane=1000)
    assert current["sh_degree"] == 0 and current["background"] == "#152437"
    scaled, _ = client.capture()
    assert (frame["width"], frame["height"]) == (scaled["width"], scaled["height"])
    client.call(render, near_plane=0.2, far_plane=0, render_scale=1, sh_degree=-1,
                model_visible=False)
    assert client.capture()[1] == blank
    client.call(render, model_visible=True, background=initial["background"])
    client.call("camera.set_fov", degrees=180, error="invalid_argument")
    changed = client.call("camera.set_fov", degrees=60)
    assert changed["camera"]["camera_id"] is None
    assert abs(changed["rendering"]["vertical_fov"] - 60) < 1e-4
    client.call("camera.jump_to", camera_id=camera_id)
    client.call("viewport.set_guides", visible=True)
    orbit = client.call("camera.orbit", yaw_degrees=12, pitch_degrees=4)["camera"]
    assert orbit["camera_id"] is None
    assert orbit["rotation_wxyz"] != state["camera"]["rotation_wxyz"]
    pan = client.call("camera.pan", dx_pixels=20, dy_pixels=10)["camera"]
    assert pan["translation"] != orbit["translation"]
    zoom = client.call("camera.zoom", factor=0.9)["camera"]
    assert zoom["translation"] != pan["translation"]
    client.call("camera.zoom", factor=0, error="invalid_argument")
    client.call("camera.frame_model")

    if args.training:
        check_training(client, *(path.resolve() for path in args.training))

    print("Viewer MCP integration check passed")


if __name__ == "__main__":
    main()
