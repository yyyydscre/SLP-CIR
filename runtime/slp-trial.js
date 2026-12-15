const { spawn } = require("node:child_process");
const { randomUUID } = require("node:crypto");
const path = require("node:path");
const { createInterface } = require("node:readline");

class WorkbenchError extends Error {
  constructor(code, message, details = null, statusCode = 400) {
    super(message);
    this.name = "WorkbenchError";
    this.code = code;
    this.details = details;
    this.statusCode = statusCode;
  }
}

function normalizeFault(body) {
  const boatId = body?.boatId;
  const time = body?.time;
  if (typeof boatId !== "string" || !/^auv-0[1-5]$/.test(boatId)) {
    throw new WorkbenchError("SLP_BOAT", "请选择 AUV-01 至 AUV-05。");
  }
  if (!Number.isFinite(time) || time < 0 || time >= 23130 || !Number.isInteger(time * 2)) {
    throw new WorkbenchError("SLP_TIME", "故障时刻需在 0 至 23129.5 秒之间，步长为 0.5 秒。");
  }
  return { boatId, time };
}

function createTrialRuntime(rootDir) {
  const recent = new Map();
  let active;
  const python = process.env.SLP_PYTHON || "python";

  function start(body) {
    const fault = normalizeFault(body);
    if (active) throw new WorkbenchError("SLP_BUSY", "当前已有故障试验在计算。", null, 409);
    const child = spawn(python, [
      "-B", path.join(rootDir, "scripts/run-slp-trial.py"),
      "--source", rootDir, "--boat", fault.boatId, "--time", String(fault.time)
    ], {
      cwd: rootDir, windowsHide: true, stdio: ["ignore", "pipe", "pipe"],
    });
    const trial = {
      id: randomUUID(), fault, child, phase: "preparing", time: 0, ratio: 0,
      version: 0, replay: null, reason: null
    };
    active = trial;
    recent.set(trial.id, trial);
    if (recent.size > 3) recent.delete(recent.keys().next().value);
    let stderr = "";
    child.stderr.setEncoding("utf8");
    child.stderr.on("data", chunk => { stderr = (stderr + chunk).slice(-4096); });
    createInterface({ input: child.stdout }).on("line", line => {
      try {
        applyWorkerMessage(trial, JSON.parse(line));
      } catch (error) {
        trial.reason = "原仿真输出无法读取。";
        console.error("SLP-CIR worker output:", error.message);
        child.kill();
      }
    });
    child.on("error", error => {
      trial.reason = "原仿真运行器无法启动。";
      console.error("SLP-CIR worker:", error.message);
    });
    child.on("close", code => {
      if (active === trial) active = null;
      if (trial.phase === "cancelled") return;
      if (code !== 0 || trial.phase !== "done") {
        trial.phase = "failed";
        trial.reason ||= "原仿真试验未能完成。";
        if (stderr) console.error("SLP-CIR worker:", stderr.trimEnd());
      }
    });
    return status(trial);
  }

  function get(id) {
    const trial = recent.get(id);
    if (!trial) throw new WorkbenchError("SLP_NOT_FOUND", "找不到这次故障试验。", null, 404);
    return trial;
  }

  return {
    start,
    read: id => status(get(id)),
    replay(id) {
      const trial = get(id);
      if (!available(trial)) throw new WorkbenchError("SLP_WAITING", "三维轨迹还在计算中。", null, 409);
      return trial.replay;
    },
    cancel(id) {
      const trial = get(id);
      if (active === trial && trial.phase !== "done") {
        trial.phase = "cancelled";
        trial.child.kill();
      }
      return status(trial);
    }
  };
}

function applyWorkerMessage(trial, message) {
  if (trial.phase === "cancelled") return;
  if (message.kind === "init") {
    trial.replay = message.replay;
    trial.phase = "running";
  } else if (message.kind === "chunk") {
    const replay = trial.replay;
    trial.time = replay.end = message.end;
    trial.ratio = message.ratio;
    replay.events = message.events;
    replay.grid.faultCells = message.faultCells;
    replay.takeoverRevisions = message.revisions;
    for (const [index, at] of message.coverage) replay.grid.firstCover[index] = at;
    for (const [boat, rows] of Object.entries(message.tracks)) replay.tracks[boat].push(...rows);
    trial.version++;
  } else if (message.kind === "done") {
    trial.phase = "done";
    trial.reason = message.reason;
  }
}

function available(trial) {
  return Boolean(trial.replay && Object.values(trial.replay.tracks).every(rows => rows.length));
}

function status(trial) {
  return {
    id: trial.id, fault: trial.fault, phase: trial.phase, time: trial.time, ratio: trial.ratio,
    version: trial.version, available: available(trial), reason: trial.reason,
    faultApplied: Boolean(trial.replay?.events.fault), pageReceived: Boolean(trial.replay?.events.page),
    assigned: Boolean(trial.replay?.events.commit),
    milestones: Object.keys(trial.replay?.events || {}).length
  };
}

module.exports = { createTrialRuntime, WorkbenchError };
