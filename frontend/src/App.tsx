import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import {
  createHospital,
  getApiHealth,
  getExperimentSummary,
  getHospitals,
  updateHospitalStatus,
  deleteHospital,
  predictImage,
  getPredictionModelStatus,
  getDemoImages,
  predictDemoImage,
  getDemoImageUrl,
  getTrainingStatus,
  startTraining,
  stopTraining,
  getTrainingLogs,
  getTrainingNetwork,
  getLatestDpRun,
  type TrainingStatus,
  type TrainingLogs,
  type ExperimentSummary,
  type Hospital,
  type HospitalCreate,
  type RoundMetric,
  type PredictionResponse,
  type DemoImage,
  type DemoPredictionResponse,
  type ModelComparison,
  type ConfidenceIntervals,
  type Partition,
  type TrainingMode,
  type Runtime,
  type NetworkInfo,
  type SimulatedNetwork,
  type HospitalUpdate,
  type PrivacyPlan,
  type DpRunSummary,
} from "./services/api";

type ApiState = "checking" | "online" | "offline";
const workspaceNav = ["Overview", "Hospitals", "Federated training", "Predictions", "Analytics"];
const governanceNav = ["Privacy center"];
const pageTitle: Record<string, string> = { Overview: "Research overview" };

const iconPaths: Record<string, string> = {
  network: "M9 3h6v5H9zM12 8v4M6 12h12M6 12v4M18 12v4M3 16h6v5H3zM15 16h6v5h-6z",
  flask: "M9 3h6M10 3v6L5 19a1.5 1.5 0 0 0 1.3 2h11.4A1.5 1.5 0 0 0 19 19l-5-10V3M7.5 15h9",
  overview: "M4 4h6v7H4zM14 4h6v4h-6zM14 12h6v8h-6zM4 15h6v5H4z",
  hospitals: "M5 21V4h9v17M14 9h5v12M3 21h18M8 8h3M8 12h3M8 16h3",
  training: "M9 3h6v5H9zM12 8v4M6 12h12M6 12v4M18 12v4M3 16h6v5H3zM15 16h6v5h-6z",
  predictions: "M9 3h5l1 4-3 2-3-2zM8 21h9M12 21v-4M7 14a5 5 0 0 0 9-2",
  analytics: "M4 20V10M10 20V4M16 20v-8M22 20H2",
  privacy: "M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6zM9 12l2 2 4-4",
  chevron: "M9 6l6 6-6 6",
  refresh: "M20 11a8 8 0 0 0-14-4L4 9M4 4v5h5M4 13a8 8 0 0 0 14 4l2-2M20 20v-5h-5",
  pulse: "M3 12h4l3-8 4 16 3-8h4",
};
const navIcon: Record<string, string> = { Overview: "overview", Hospitals: "hospitals", "Federated training": "training", Predictions: "predictions", Analytics: "analytics", "Privacy center": "privacy" };

function Icon({ name, size = 18 }: { name: string; size?: number }) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={iconPaths[name]} /></svg>;
}
const initialForm: HospitalCreate = { hospital_code: "", name: "", city: "", country: "India", dataset_name: "BreaKHis" };
const pct = (value: number | null | undefined) => value === null || value === undefined ? "—" : `${(value * 100).toFixed(1)}%`;
const ci = (interval: [number, number] | null | undefined) => interval ? `${(interval[0] * 100).toFixed(0)}–${(interval[1] * 100).toFixed(0)}%` : "—";
const methodLabel = (name: string) => name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
const partitionLabel: Record<string, string> = { iid: "IID", label_skew: "Label skew", non_iid: "Label skew", feature_skew: "Feature (stain) skew" };

function AnimatedValue({ value }: { value: string }) {
  const match = value.match(/^(\d+(?:\.\d+)?)%$/);
  const target = match ? parseFloat(match[1]) : null;
  const [shown, setShown] = useState(0);
  const previous = useRef(0);
  useEffect(() => {
    if (target === null) return;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) { setShown(target); previous.current = target; return; }
    const from = previous.current, start = performance.now();
    let frame = 0;
    const tick = (now: number) => {
      const k = Math.min((now - start) / 800, 1);
      const value = from + (target - from) * (1 - Math.pow(1 - k, 3));
      setShown(value); previous.current = value;
      if (k < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [target]);
  return <>{target === null ? value : `${shown.toFixed(2)}%`}</>;
}

function MetricCard({ label, value, detail, accent = "", footer, ready = false }: { label: string; value: string; detail: string; accent?: string; footer?: string; ready?: boolean }) {
  return <article className="stat-card"><span>{label}</span><strong className={accent}><AnimatedValue value={value}/></strong><small>{detail}</small>{footer && <div className={`stat-foot ${ready ? "ready" : ""}`}><i />{footer}</div>}</article>;
}

function LineChart({ data, field, label, color, max = 1 }: { data: RoundMetric[]; field: "accuracy" | "validation_loss"; label: string; color: string; max?: number }) {
  const [hover, setHover] = useState<number | null>(null);
  const width = 620, height = 210, left = 42, right = 18, top = 16, bottom = 34;
  const innerW = width - left - right, innerH = height - top - bottom;
  const xAt = (i: number) => left + (data.length < 2 ? 0 : i * innerW / (data.length - 1));
  const yAt = (v: number) => top + innerH * (1 - Math.min(v / max, 1));
  const step = data.length < 2 ? innerW : innerW / (data.length - 1);
  const fmt = (v: number) => field === "accuracy" ? pct(v) : v.toFixed(4);
  const points = data.map((item, i) => `${xAt(i)},${yAt(item[field])}`).join(" ");
  const active = hover === null ? null : data[hover];
  const tipX = hover === null ? 0 : Math.min(Math.max(xAt(hover) - 52, left), width - right - 104);
  const tipY = hover === null || !active ? 0 : Math.max(yAt(active[field]) - 52, 2);
  return <div className="chart-panel"><div className="chart-title"><h3>{label}</h3><span>Rounds 0–5 · hover for values</span></div>
    <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label} className="line-chart" onMouseLeave={() => setHover(null)}>
      {[0, 1, 2, 3, 4].map((tick) => { const y = top + tick * innerH / 4; return <g key={tick}><line x1={left} x2={width-right} y1={y} y2={y} stroke="#e6e8e2"/><text x={left-9} y={y+4} textAnchor="end" fill="#6b7787" fontSize="11">{field === "accuracy" ? `${100 - tick*25}%` : (max - tick*max/4).toFixed(2)}</text></g>; })}
      {hover !== null && <line x1={xAt(hover)} x2={xAt(hover)} y1={top} y2={top + innerH} stroke={color} strokeOpacity="0.35" strokeDasharray="3 4"/>}
      <polyline className="chart-line" pathLength={1} points={points} fill="none" stroke={color} strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
      {data.map((item, i) => <g key={item.round}><circle className="chart-dot" cx={xAt(i)} cy={yAt(item[field])} r={hover === i ? 6.5 : 4.5} fill={color} stroke="#ffffff" strokeWidth="2"/><text x={xAt(i)} y={height-9} textAnchor="middle" fill={hover === i ? "#1f2a26" : "#6b7787"} fontSize="11" fontWeight={hover === i ? 600 : 400}>{item.round}</text></g>)}
      {data.map((item, i) => <rect key={`hit-${item.round}`} x={xAt(i) - step / 2} y={top} width={step} height={innerH + bottom} fill="transparent" onMouseEnter={() => setHover(i)} onFocus={() => setHover(i)} />)}
      {active && <g className="chart-tip" transform={`translate(${tipX} ${tipY})`} pointerEvents="none"><rect width="104" height="40" rx="6" fill="#1e2925"/><text x="10" y="16" fill="#aebbb4" fontSize="11">{active.round === 0 ? "Initial" : `Round ${active.round}`}</text><text x="10" y="32" fill="#ffffff" fontSize="13" fontWeight="600">{fmt(active[field])}</text></g>}
    </svg></div>;
}

function ComparisonBars({ summary }: { summary: ExperimentSummary }) {
  const metrics = ["accuracy", "recall", "specificity", "f1", "roc_auc"] as const;
  const names: Record<(typeof metrics)[number], string> = { accuracy: "Accuracy", recall: "Sensitivity", specificity: "Specificity", f1: "F1-score", roc_auc: "ROC-AUC" };
  const [first, second] = summary.comparison;
  if (!first) return null;
  const value = (row: ModelComparison | undefined, metric: (typeof metrics)[number]) => (row?.[metric] as number | null | undefined) ?? null;
  return <div className="panel"><div className="panel-heading"><div><h2>Test-set model comparison</h2><p>Evaluated on the same {summary.experiment.test_specimens ?? "?"} held-out specimens</p></div><span className="pill">{summary.validity.trustworthy ? "Patient-level split" : "Legacy results"}</span></div>
    <div className="legend"><span><i className="legend-dot centralized"/>{methodLabel(first.model)}</span>{second && <span><i className="legend-dot federated"/>{methodLabel(second.model)}</span>}</div>
    <div className="comparison-list">{metrics.map((metric) => { const a = value(first, metric); const b = value(second, metric); return <div className="compare-row" key={metric}><div className="compare-label">{names[metric]}</div><div className="compare-bars"><div className="bar-track"><div className="bar-fill centralized-fill" style={{ width: `${(a ?? 0)*100}%` }}/></div>{second && <div className="bar-track"><div className="bar-fill federated-fill" style={{ width: `${(b ?? 0)*100}%` }}/></div>}</div><div className="compare-values"><span>{pct(a)}</span>{second && <strong>{pct(b)}</strong>}</div></div>; })}</div>
    <p className="subtle-note">A single small test split cannot separate these models reliably; see the confidence intervals and cross-validation results on the Analytics page.</p>
  </div>;
}

function ValidityNotice({ summary }: { summary: ExperimentSummary | null }) {
  if (!summary || summary.validity.warnings.length === 0) return null;
  return <section className="notice">{summary.validity.warnings.map((warning) => <span key={warning}><strong>Caution: </strong>{warning}</span>)}</section>;
}

function latestUpdates(history: RoundMetric[]): { round: number; updates: HospitalUpdate[] } | null {
  for (let index = history.length - 1; index >= 0; index -= 1) {
    const updates = history[index].hospital_updates;
    if (updates?.length) return { round: history[index].round, updates };
  }
  return null;
}

function classSplit(counts: Partial<Record<"benign" | "malignant", number>>) {
  return `${counts.benign ?? 0} benign · ${counts.malignant ?? 0} malignant`;
}

type SafeguardStatus = "done" | "partial" | "missing";

function Safeguard({ name, status, label, detail }: { name: string; status: SafeguardStatus; label: string; detail: string }) {
  const tone = status === "done" ? "service-ready" : status === "partial" ? "service-partial" : "service-pending";
  return <div className="safeguard">
    <div><strong>{name}</strong><span>{detail}</span></div>
    <b className={tone}>{label}</b>
  </div>;
}

function PrivacyCenter({ run, onTrain }: { run: DpRunSummary | null | undefined; onTrain: () => void }) {
  const metric = (value: number | null | undefined) => value === null || value === undefined ? "—" : value.toFixed(2);
  return <>
    <section className="panel">
      <div className="panel-heading">
        <div><h2>Differential privacy</h2><p>Patient-level DP-SGD, enforced by each hospital</p></div>
        <span className="pill prediction-ready">Implemented</span>
      </div>
      <dl className="privacy-facts">
        <div><dt>Protected unit</dt><dd>One patient: all of their slides and images</dd></div>
        <div><dt>Guarantee</dt><dd>(ε ≤ 8, δ = 10⁻⁵) per hospital over a whole run; covers every patient, since hospitals hold different patients</dd></div>
        <div><dt>Mechanism</dt><dd>Poisson-sample patients, clip each patient's gradient, add Gaussian noise, track ε with an RDP accountant</dd></div>
        <div><dt>Who enforces it</dt><dd>Each hospital, with its own accountant; it refuses any round that would exceed its budget</dd></div>
        <div><dt>Leaves a hospital</dt><dd>Noisy model weights, ε and δ only; no patient counts or statistics</dd></div>
        <div><dt>Trained under DP</dt><dd>Classifier head, on a frozen public ImageNet backbone</dd></div>
      </dl>
    </section>

    <section className="panel">
      <div className="panel-heading">
        <div><h2>Latest private training run</h2><p>{run ? `Run ${run.run_id}${run.hospitals.length ? ` · ${run.hospitals.join(", ")}` : ""}${run.runtime ? ` · ${run.runtime === "docker" ? "Docker containers" : "isolated processes"}` : ""}` : "No private run yet"}</p></div>
        {run && <span className={`hospital-status ${run.completed ? "active" : "inactive"}`}>{run.completed ? "completed" : "incomplete"}</span>}
      </div>
      {run === undefined ? <div className="empty-state">Loading…</div>
        : run === null ? <div className="empty-state"><strong>No differentially private run yet</strong><span>Choose “Differentially private” on the Federated training page.</span><button className="secondary-button" onClick={onTrain}>Go to Federated training</button></div>
        : <>
          <div className="budget">
            <div className="training-progress-heading"><strong>Privacy budget spent</strong><span>ε {metric(run.epsilon_spent)} of {run.target_epsilon ?? 8} · δ {run.delta ?? "—"}</span></div>
            <div className="training-progress-track"><div className="training-progress-fill" style={{ width: `${Math.min(100, ((run.epsilon_spent ?? 0) / (run.target_epsilon ?? 8)) * 100)}%` }}/></div>
          </div>
          <section className="stats-grid privacy-stats">
            <MetricCard label="Rounds" value={`${run.rounds}/${run.planned_rounds ?? run.rounds}`} detail={`Best round ${run.best_round ?? "—"}`}/>
            <MetricCard label="Noise multiplier σ" value={metric(run.noise_multiplier)} detail="Calibrated before training"/>
            <MetricCard label="Validation AUC" value={metric(run.validation_auc)} detail="Best round"/>
            <MetricCard label="Specificity" value={pct(run.validation_specificity)} detail={`Sensitivity ${pct(run.validation_sensitivity)}`}/>
          </section>
          {(run.validation_auc ?? 1) < 0.6 && <div className="feedback warn-feedback">
            The guarantee held, but this private model has not learned to separate benign from malignant (AUC {metric(run.validation_auc)}). With only about {Math.max(1, Math.round(42 / Math.max(1, run.hospitals.length)))} training patients per hospital, the noise needed to hide any one patient outweighs the signal. Private models need far more patients.
          </div>}
        </>}
    </section>

    <section className="panel">
      <div className="panel-heading"><div><h2>All safeguards</h2><p>What this prototype protects, and what it does not</p></div></div>
      <Safeguard name="Data stays at each hospital" status="done" label="Implemented" detail="Each hospital trains only on its own folder; in Docker it can see nothing else, read-only."/>
      <Safeguard name="Federated averaging (FedAvg)" status="done" label="Implemented" detail="Only model weights travel to the coordinator; images never leave a hospital."/>
      <Safeguard name="Patient-level differential privacy" status="done" label="Implemented" detail="Optional DP-SGD mode with a hospital-enforced budget (above)."/>
      <Safeguard name="Validation patients at the coordinator" status="partial" label="Not covered by DP" detail="Used to monitor rounds and pick the best one; repeated runs on the same patients also add up their ε."/>
      <Safeguard name="Secure aggregation / encryption" status="missing" label="Not implemented" detail="The coordinator sees each hospital's (noisy) update."/>
      <Safeguard name="Encrypted transport (TLS) and hospital login" status="missing" label="Not enabled" detail="Fine for a simulation on one computer; required before real hospitals connect."/>
      <p className="subtle-note">The hospitals are simulated on one computer from one public dataset. Do not describe this setup as a deployed, production-secure hospital network.</p>
    </section>
  </>;
}

function PrivacyPanel({ plan, updates, rounds }: {
  plan: PrivacyPlan | undefined;
  updates: { round: number; updates: HospitalUpdate[] } | null;
  rounds: number;
}) {
  const spent = updates?.updates.length ? Math.max(...updates.updates.map((u) => u.epsilon ?? 0)) : 0;
  const target = plan?.target_epsilon ?? 8;
  return <section className="panel">
    <div className="panel-heading">
      <div>
        <h2>Differential privacy</h2>
        <p>Patient-level DP-SGD. Each hospital adds the noise itself and refuses any round that would exceed its budget.</p>
      </div>
      <span className="pill">ε ≤ {target}</span>
    </div>
    {!plan
      ? <div className="empty-state">The privacy plan appears when the coordinator starts.</div>
      : <>
        <div className="budget">
          <div className="training-progress-heading">
            <strong>Privacy budget spent (worst hospital)</strong>
            <span>ε {spent.toFixed(2)} of {target}{updates ? ` · after round ${updates.round}` : ""}</span>
          </div>
          <div className="training-progress-track"><div className="training-progress-fill" style={{ width: `${Math.min(100, (spent / target) * 100)}%` }}/></div>
        </div>
        <dl className="privacy-facts">
          <div><dt>Protected unit</dt><dd>One patient (all slides and images)</dd></div>
          <div><dt>Guarantee</dt><dd>(ε = {target}, δ = {plan.delta}) per hospital, over the whole run</dd></div>
          <div><dt>Noise multiplier σ</dt><dd>{plan.noise_multiplier.toFixed(3)}</dd></div>
          <div><dt>Clipping norm C</dt><dd>{plan.max_grad_norm} per patient</dd></div>
          <div><dt>Patients sampled per step</dt><dd>{(plan.sample_rate * 100).toFixed(0)}% (Poisson)</dd></div>
          <div><dt>Steps</dt><dd>{plan.local_steps} per round × {rounds} rounds = {plan.total_steps}</dd></div>
          <div><dt>Trained</dt><dd>Classifier head only, on a frozen public ImageNet backbone</dd></div>
          <div><dt>Sent to the coordinator</dt><dd>Noisy weights, ε and δ only; no patient counts or statistics</dd></div>
        </dl>
        <p className="subtle-note">Not covered: the coordinator's own validation patients, and repeated runs on the same patients, whose ε add up.</p>
      </>}
  </section>;
}

function NetworkPanel({ network, updates, runtime }: {
  network: SimulatedNetwork | null;
  updates: { round: number; updates: HospitalUpdate[] } | null;
  runtime: Runtime;
}) {
  if (!network) {
    return <section className="panel"><div className="panel-heading"><div><h2>Simulated hospital network</h2>
      <p>Built automatically when you start training.</p></div></div></section>;
  }
  const byId = new Map(updates?.updates.map((update) => [update.hospital_id, update]) ?? []);
  const where = (folder: string) => runtime === "docker" ? `container ${folder}` : `process · ${folder}/`;
  return <section className="panel">
    <div className="panel-heading">
      <div>
        <h2>Simulated hospital network</h2>
        <p>{network.num_hospitals} hospitals · {network.partition.replace(/_/g, " ")} split · each holds only its own patients{updates ? ` · updates from round ${updates.round}` : ""}</p>
      </div>
      <span className="pill">{network.storage === "hardlink" ? "Hard-linked images" : "Copied images"}</span>
    </div>
    <div className="network-grid">
      <div className="network-node coordinator">
        <span className="network-role">Coordinator</span>
        <strong>Aggregation server</strong>
        <small>{where("server")}</small>
        <dl>
          <div><dt>Validation patients</dt><dd>{network.server.patients}</dd></div>
          <div><dt>Classes</dt><dd>{classSplit(network.server.patients_by_class)}</dd></div>
          <div><dt>Does</dt><dd>Averages weights (FedAvg), picks the best round</dd></div>
        </dl>
      </div>
      {network.hospitals.map((hospital) => {
        const update = byId.get(hospital.id);
        return <div className="network-node" key={hospital.id}>
          <span className="network-role">Hospital {hospital.id}</span>
          <strong>{hospital.name}</strong>
          <small>{where(hospital.folder)}</small>
          <dl>
            <div><dt>Patients</dt><dd>{hospital.patients} ({classSplit(hospital.patients_by_class)})</dd></div>
            <div><dt>Slides / images</dt><dd>{hospital.slides} / {hospital.images.toLocaleString()}</dd></div>
            <div><dt>Last update sent</dt><dd>{update
              ? `${update.update_mb.toFixed(1)} MB of weights${update.train_loss !== undefined ? ` · loss ${update.train_loss.toFixed(3)}` : ""}${update.epsilon !== undefined ? ` · ε ${update.epsilon.toFixed(2)}` : ""}`
              : "—"}</dd></div>
          </dl>
        </div>;
      })}
    </div>
  </section>;
}

export default function App() {
  const [apiState, setApiState] = useState<ApiState>("checking");
  const [activePage, setActivePage] = useState("Overview");
  const [hospitals, setHospitals] = useState<Hospital[]>([]);
  const [hospitalsAvailable, setHospitalsAvailable] = useState(true);
  const [summary, setSummary] = useState<ExperimentSummary | null>(null);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [form, setForm] = useState<HospitalCreate>(initialForm);
  const [showForm, setShowForm] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");
  const [predictionFile, setPredictionFile] = useState<File | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [predictionBusy, setPredictionBusy] = useState(false);
  const [predictionModelReady, setPredictionModelReady] = useState<boolean | null>(null);
  const [predictionMessage, setPredictionMessage] = useState("");
  const [demoImages, setDemoImages] = useState<DemoImage[]>([]);
  const [demoPredictions, setDemoPredictions] = useState<
    Record<string, DemoPredictionResponse>
  >({});
  const [demoBusy, setDemoBusy] = useState<string | null>(null);
  const [demoFilter, setDemoFilter] = useState<"all" | "benign" | "malignant">("all");
  const [demoError, setDemoError] = useState("");
  const [trainingStatus, setTrainingStatus] = useState<TrainingStatus | null>(null);
  const [trainingLogs, setTrainingLogs] = useState<Record<string, string>>({});
  const [trainingBusy, setTrainingBusy] = useState(false);
  const [trainingPartition, setTrainingPartition] = useState<Partition>("iid");
  const [trainingMode, setTrainingMode] = useState<TrainingMode>("standard");
  const [trainingRuntime, setTrainingRuntime] = useState<Runtime>("process");
  const [networkInfo, setNetworkInfo] = useState<NetworkInfo | null>(null);
  const [latestDp, setLatestDp] = useState<DpRunSummary | null | undefined>(undefined);
  const [trainingError, setTrainingError] = useState("");
  const [refreshing, setRefreshing] = useState(false);

  const loadHospitals = useCallback(async () => {
    setLoading(true); setError("");
    try { setHospitals(await getHospitals()); setHospitalsAvailable(true); }
    catch (err) { setHospitalsAvailable(false); setError(err instanceof Error ? err.message : "Unable to load hospitals."); }
    finally { setLoading(false); }
  }, []);

  const loadExperiment = useCallback(async () => {
    try { setSummary(await getExperimentSummary()); }
    catch (err) { setError(err instanceof Error ? err.message : "Unable to load experiment metrics."); }
  }, []);

  useEffect(() => {
    getApiHealth().then(() => setApiState("online")).catch(() => setApiState("offline"));
  }, []);
  useEffect(() => { if (apiState === "online") { void loadHospitals(); void loadExperiment(); } }, [apiState, loadHospitals, loadExperiment]);

  const refreshTraining = useCallback(async () => {
    try {
      const [status, logs] = await Promise.all([
        getTrainingStatus(),
        getTrainingLogs(100),
      ]);
      setTrainingStatus(status);
      setTrainingLogs(logs.logs ?? {});
      setTrainingError("");
    } catch (err) {
      setTrainingError(err instanceof Error ? err.message : "Unable to load training status.");
    }
  }, []);

  const loadNetwork = useCallback(async () => {
    try { setNetworkInfo(await getTrainingNetwork()); }
    catch { /* the network panel just stays empty */ }
  }, []);

  useEffect(() => { if (apiState === "online") void loadNetwork(); }, [apiState, loadNetwork]);

  useEffect(() => {
    if (activePage !== "Privacy center" || apiState !== "online") return;
    getLatestDpRun().then(setLatestDp).catch(() => setLatestDp(null));
  }, [activePage, apiState, trainingStatus?.status]);

  useEffect(() => {
    if (apiState !== "online") return;
    void refreshTraining();
    const timer = window.setInterval(() => void refreshTraining(), 4000);
    return () => window.clearInterval(timer);
  }, [apiState, refreshTraining]);

  async function handleStartTraining() {
    setTrainingBusy(true);
    setTrainingError("");
    try {
      await startTraining(trainingPartition, trainingMode, trainingRuntime);
      await refreshTraining();
    } catch (err) {
      setTrainingError(err instanceof Error ? err.message : "Unable to start training.");
    } finally {
      setTrainingBusy(false);
    }
  }

  async function handleStopTraining() {
    setTrainingBusy(true);
    setTrainingError("");
    try {
      await stopTraining();
      await refreshTraining();
    } catch (err) {
      setTrainingError(err instanceof Error ? err.message : "Unable to stop training.");
    } finally {
      setTrainingBusy(false);
    }
  }

  async function handleCreateHospital(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setSaving(true); setError(""); setSuccess("");
    try { await createHospital({ ...form, hospital_code: form.hospital_code.trim(), name: form.name.trim(), city: form.city.trim(), country: form.country.trim(), dataset_name: form.dataset_name?.trim() || null }); setForm(initialForm); setShowForm(false); setSuccess("Hospital registered successfully."); await loadHospitals(); }
    catch (err) { setError(err instanceof Error ? err.message : "Hospital registration failed."); }
    finally { setSaving(false); }
  }

  async function handleDeleteHospital(hospital: Hospital) {
    if (!window.confirm(`Delete ${hospital.name}? This removes its record permanently. To leave it out of training but keep it, use Deactivate instead.`)) return;
    setError(""); setSuccess("");
    try { await deleteHospital(hospital.id); setHospitals((current) => current.filter((item) => item.id !== hospital.id)); setSuccess(`${hospital.name} was deleted.`); }
    catch (err) { setError(err instanceof Error ? err.message : "Unable to delete hospital."); }
  }

  async function handleStatusChange(hospital: Hospital) {
    setError(""); setSuccess("");
    try { const updated = await updateHospitalStatus(hospital.id, !hospital.is_active); setHospitals((current) => current.map((item) => item.id === updated.id ? updated : item)); setSuccess(`${updated.name} is now ${updated.is_active ? "active" : "inactive"}.`); }
    catch (err) { setError(err instanceof Error ? err.message : "Unable to update hospital."); }
  }

  useEffect(() => {
    if (activePage === "Predictions" && apiState === "online") {
      getPredictionModelStatus()
        .then((status) => {
          setPredictionModelReady(status.available);
          setPredictionMessage(status.message);
        })
        .catch((err) => {
          setPredictionModelReady(false);
          setPredictionMessage(err instanceof Error ? err.message : "Unable to check model status.");
        });
    }
  }, [activePage, apiState]);
  useEffect(() => {
    if (activePage !== "Predictions" || apiState !== "online") return;

    getDemoImages()
      .then((images: DemoImage[]) => {
        setDemoImages(images);
        setDemoError("");
      })
      .catch((err: unknown) => {
        setDemoError(
          err instanceof Error ? err.message : "Unable to load demo images."
        );
      });
  }, [activePage, apiState]);

  async function handlePredictionSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!predictionFile) return;
    setPredictionBusy(true);
    setError("");
    setSuccess("");
    setPrediction(null);
    try {
      const result = await predictImage(predictionFile);
      setPrediction(result);
      setSuccess("Image processed successfully.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction request failed.");
    } finally {
      setPredictionBusy(false);
    }
  }

  const activeHospitals = useMemo(() => hospitals.filter((hospital) => hospital.is_active), [hospitals]);
  async function handleDemoPrediction(specimenId: string) {
    setDemoBusy(specimenId);
    setDemoError("");
    setError("");

    try {
      const result = await predictDemoImage(specimenId);

      setDemoPredictions((current) => ({
        ...current,
        [specimenId]: result,
      }));
    } catch (err) {
      setDemoError(
        err instanceof Error ? err.message : "Demo prediction failed."
      );
    } finally {
      setDemoBusy(null);
    }
  }
  const rounds = summary?.rounds ?? [];
  const filteredDemoImages = demoImages.filter(
    (image) => demoFilter === "all" || image.actual === demoFilter
  );

  const completedDemoResults = Object.values(demoPredictions);

  const demoCorrectCount = completedDemoResults.filter(
    (result) => result.correct
  ).length;

  const demoAccuracy =
    completedDemoResults.length > 0
      ? (demoCorrectCount / completedDemoResults.length) * 100
      : 0;
  const pageDescription: Record<string, string> = {
    Overview: "Your network, experiments, and model performance at a glance.",
    Hospitals: "Manage the institutions participating in your research network.",
    "Federated training": "Launch and monitor federated training runs.",
    Predictions: "Run inference with the currently served DenseNet121 checkpoint.",
    Analytics: "Compare training methods on held-out patients, with confidence intervals.",
    "Privacy center": "Differential privacy, the latest private run, and every safeguard's status.",
  };

  const primaryRow = summary?.comparison.find((x) => x.model.toLowerCase().startsWith("federated")) ?? summary?.comparison[0];
  const footerText = summary ? "From saved experiment results" : "Awaiting experiment data";

  async function refreshAll() {
    setRefreshing(true);
    try {
      await getApiHealth();
      setApiState("online");
      await Promise.all([loadHospitals(), loadExperiment(), refreshTraining()]);
    } catch { setApiState("offline"); }
    finally { setRefreshing(false); }
  }

  function renderOverview() {
    return <>
      <section className="notice"><strong>Completed historical experiment</strong><span>These metrics are loaded from saved experiment artifacts. They do not indicate that a training job is currently running.</span></section>
      <ValidityNotice summary={summary}/>
      <section className="stats-grid">
        <MetricCard label="Federated rounds" value={summary ? `${summary.experiment.rounds_completed}/${summary.experiment.configured_rounds}` : "—"} detail="Completed training rounds" accent="good" footer={footerText} ready={!!summary}/>
        <MetricCard label="Test ROC-AUC" value={primaryRow ? pct(primaryRow.roc_auc) : "—"} detail={primaryRow?.ci95?.roc_auc ? `95% CI ${ci(primaryRow.ci95.roc_auc)}` : "Held-out test performance"} footer={footerText} ready={!!summary}/>
        <MetricCard label="Participating hospitals" value={summary ? `${summary.experiment.participating_hospitals}/${summary.experiment.total_hospitals}` : "—"} detail="Simulated research clients" footer={footerText} ready={!!summary}/>
        <MetricCard label="Test sensitivity" value={primaryRow ? pct(primaryRow.recall) : "—"} detail={primaryRow?.ci95?.sensitivity ? `95% CI ${ci(primaryRow.ci95.sensitivity)}` : "Malignant specimens detected"} footer={footerText} ready={!!summary}/>
      </section>
      <section className="hero-card"><div className="hero-icon"><Icon name="flask" size={20}/></div><div><h2>Federated breast cancer classification</h2><p>A DenseNet121 model that separates benign from malignant BreaKHis histopathology images. Each simulated hospital trains on its own data, and only model weights are combined with FedAvg.</p></div></section>
      <section className="content-grid">
        <div className="panel"><div className="panel-heading"><div><h2>Federated network</h2><p>Registered hospital records from PostgreSQL</p></div><span className="pill">{hospitals.length} registered</span></div>
          {hospitals.length ? <div className="hospital-preview">{hospitals.slice(0, 4).map((hospital) => <div className="service-row" key={hospital.id}><span>{hospital.name}<small className="hospital-subtitle">{hospital.hospital_code} · {hospital.city}</small></span><b className={hospital.is_active ? "service-ready" : "service-pending"}>{hospital.is_active ? "Active" : "Inactive"}</b></div>)}</div> : <div className="empty-state"><strong>{loading ? "Loading hospitals…" : "No hospital records"}</strong><span>Register simulated clients from the Hospitals page.</span></div>}
        </div>
        <div className="panel"><div className="panel-heading"><div><h2>Experiment configuration</h2><p>Recorded run configuration</p></div></div>
          <div className="service-row"><span>Model architecture</span><b>DenseNet121</b></div><div className="service-row"><span>Aggregation</span><b>{summary?.experiment.algorithm ?? "FedAvg"}</b></div><div className="service-row"><span>Rounds (head-only warm-up)</span><b>{summary ? `${summary.experiment.configured_rounds} (${summary.experiment.warmup_rounds ?? 0})` : "—"}</b></div><div className="service-row"><span>Local epochs / round</span><b>{summary?.experiment.local_epochs ?? "—"}</b></div><div className="service-row"><span>Served checkpoint</span><b>{summary?.experiment.checkpoint ?? "none"}</b></div>
        </div>
      </section>
      {summary && <div className="charts-grid"><LineChart data={rounds} field="accuracy" label="Global validation accuracy" color="#24523f"/><LineChart data={rounds} field="validation_loss" label="Global validation loss" color="#9a7b3c" max={0.8}/></div>}
      {summary && <ComparisonBars summary={summary}/>}
    </>;
  }

  function renderHospitals() {
    return <><section className="stats-grid"><MetricCard label="Total hospitals" value={String(hospitals.length)} detail="Registered clients"/><MetricCard label="Active" value={String(activeHospitals.length)} detail="Enabled records"/><MetricCard label="Inactive" value={String(hospitals.length-activeHospitals.length)} detail="Disabled records"/><MetricCard label="Backend" value={apiState === "online" ? "Online" : "Offline"} detail="FastAPI connection" accent={apiState === "online" ? "good" : ""}/></section>
      <section className="panel hospitals-panel"><div className="panel-heading"><div><h2>Hospital management</h2><p>Every active hospital takes part in the next federated training run, each with its own share of the patients.</p></div><div className="hospital-actions"><button className="secondary-button" onClick={() => void loadHospitals()} disabled={loading}>Refresh</button><button className="primary-button" onClick={() => setShowForm((value) => !value)}>{showForm ? "Close form" : "+ Add hospital"}</button></div></div>
        {showForm && <form className="hospital-form" onSubmit={handleCreateHospital}><h3>Register a hospital</h3><div className="form-grid"><label>Hospital code *<input required minLength={2} maxLength={50} value={form.hospital_code} placeholder="HOSP-001" onChange={(e) => setForm({ ...form, hospital_code: e.target.value })}/></label><label>Hospital name *<input required minLength={2} maxLength={150} value={form.name} placeholder="Delhi Research Hospital" onChange={(e) => setForm({ ...form, name: e.target.value })}/></label><label>City *<input required minLength={2} value={form.city} placeholder="New Delhi" onChange={(e) => setForm({ ...form, city: e.target.value })}/></label><label>Country<input required value={form.country} onChange={(e) => setForm({ ...form, country: e.target.value })}/></label><label>Dataset<select value={form.dataset_name ?? ""} onChange={(e) => setForm({ ...form, dataset_name: e.target.value || null })}><option value="">Not assigned</option><option>BreaKHis</option><option>Camelyon16</option><option>Custom</option></select></label></div><button className="primary-button" type="submit" disabled={saving}>{saving ? "Registering…" : "Register hospital"}</button></form>}
        {error && <div className="feedback error-feedback">{error}</div>}{success && <div className="feedback success-feedback">{success}</div>}
        {hospitals.length === 0 ? <div className="empty-state">{loading ? "Loading hospitals…" : "No hospitals registered yet."}</div> : <div className="table-wrapper"><table className="hospital-table"><thead><tr><th>ID</th><th>Hospital</th><th>Code</th><th>Location</th><th>Dataset</th><th>Status</th><th>Action</th></tr></thead><tbody>{hospitals.map((hospital) => <tr key={hospital.id}><td>#{hospital.id}</td><td>{hospital.name}</td><td>{hospital.hospital_code}</td><td>{hospital.city}, {hospital.country}</td><td>{hospital.dataset_name || "Not assigned"}</td><td><span className={`hospital-status ${hospital.is_active ? "active" : "inactive"}`}>{hospital.is_active ? "Active" : "Inactive"}</span></td><td><div className="row-actions"><button className="secondary-button" onClick={() => void handleStatusChange(hospital)}>{hospital.is_active ? "Deactivate" : "Activate"}</button><button className="secondary-button danger-button" onClick={() => void handleDeleteHospital(hospital)}>Delete</button></div></td></tr>)}</tbody></table></div>}
      </section></>;
  }

  function renderTraining() {
    const history = trainingStatus?.round_history?.length
      ? trainingStatus.round_history
      : rounds;
    const latest = trainingStatus?.latest_metrics ?? history[history.length - 1];
    const status = trainingStatus?.status ?? "unavailable";
    const isActive = ["starting", "running"].includes(status.toLowerCase());
    const progress = trainingStatus && trainingStatus.total_rounds > 0
      ? Math.min(100, (trainingStatus.current_round / trainingStatus.total_rounds) * 100)
      : 0;
    const maxHospitals = networkInfo?.max_hospitals ?? 10;
    const participantProblem = !hospitalsAvailable
      ? ""  // database offline: the backend falls back to unnamed hospitals
      : activeHospitals.length < 2
        ? `Federated training needs at least 2 active hospitals (${activeHospitals.length} now). Add or activate hospitals on the Hospitals page.`
        : activeHospitals.length > maxHospitals
          ? `At most ${maxHospitals} hospitals can take part (${activeHospitals.length} active). Deactivate some on the Hospitals page.`
          : "";

    return <>
      <section className="panel training-control-panel">
        <div className="panel-heading">
          <div>
            <h2>Federated training controller</h2>
            <p>Control the Flower server and monitor participating clients.</p>
          </div>
          <span className={`hospital-status ${status === "completed" ? "active" : isActive ? "active" : "inactive"}`}>
            {status.replace(/_/g, " ")}
          </span>
        </div>

        <div className="form-grid">
          <label>
            Federated data distribution
            <select
              value={trainingPartition}
              onChange={(event) => setTrainingPartition(event.target.value as Partition)}
              disabled={trainingBusy || isActive}
            >
              <option value="iid">IID — balanced across hospitals</option>
              <option value="label_skew">Label skew — different benign/malignant mixes</option>
              <option value="feature_skew">Feature skew — different stain/scanner colours</option>
            </select>
          </label>
          <label>
            Training mode
            <select
              value={trainingMode}
              onChange={(event) => setTrainingMode(event.target.value as TrainingMode)}
              disabled={trainingBusy || isActive}
            >
              <option value="standard">Standard federated (FedAvg)</option>
              <option value="dp">Differentially private (patient-level DP-SGD)</option>
            </select>
          </label>
          <label>
            Where hospitals run
            <select value={trainingRuntime} onChange={(event) => setTrainingRuntime(event.target.value as Runtime)}
              disabled={trainingBusy || isActive}>
              <option value="process">Isolated processes — quick</option>
              <option value="docker" disabled={networkInfo ? !networkInfo.docker.available : false}>
                Docker containers — one per hospital{networkInfo && !networkInfo.docker.available ? " (Docker not running)" : ""}
              </option>
            </select>
          </label>
        </div>
        <div className="participants">
          <div>
            <strong>Hospitals taking part: {activeHospitals.length}</strong>
            <span>{activeHospitals.length
              ? activeHospitals.map((hospital) => hospital.name).join(" · ")
              : "No active hospitals yet."}</span>
          </div>
          <button className="secondary-button" onClick={() => setActivePage("Hospitals")}>Add or remove hospitals</button>
        </div>
        {participantProblem && <div className="feedback warn-feedback">{participantProblem}</div>}
        <p className="subtle-note control-note">
          Every active hospital on the Hospitals page takes part. Each one trains only on its own share of the patients and sends back model weights, never images.
          {trainingRuntime === "docker"
            ? networkInfo?.docker.image === false
              ? " The first Docker run builds the image, which takes several minutes."
              : " Each container mounts only its own hospital's folder, read-only."
            : ""}
          {" "}Adding or removing a hospital, or changing the distribution, re-splits the training patients.
        </p>

        <div className="training-actions">
          <button className="primary-button" onClick={() => void handleStartTraining()}
            disabled={trainingBusy || isActive || participantProblem !== ""}>
            {trainingBusy ? "Please wait…" : "Start training"}
          </button>
          <button className="secondary-button" onClick={() => void handleStopTraining()}
            disabled={trainingBusy || !isActive}>
            Stop training
          </button>
          <button className="secondary-button" onClick={() => void refreshTraining()}
            disabled={trainingBusy}>
            Refresh status
          </button>
        </div>

        {trainingError && <div className="feedback error-feedback">{trainingError}</div>}
        {trainingStatus?.error && <div className="feedback error-feedback">{trainingStatus.error}</div>}
        {trainingStatus?.warnings?.map((warning) => <div key={warning} className="feedback warn-feedback">{warning}</div>)}

        <div className="training-progress-heading">
          <strong>Round progress</strong>
          <span>{trainingStatus?.current_round ?? 0} / {trainingStatus?.total_rounds ?? 0}</span>
        </div>
        <div className="training-progress-track">
          <div className="training-progress-fill" style={{ width: `${progress}%` }} />
        </div>

        <div className="training-run-details">
          <span>Partition <strong>{partitionLabel[trainingStatus?.partition ?? "iid"] ?? trainingStatus?.partition}</strong></span>
          <span>Mode <strong>{trainingStatus?.mode === "dp" ? "Differentially private" : "Standard"}</strong></span>
          <span>Runtime <strong>{trainingStatus?.runtime === "docker" ? "Docker containers" : "Isolated processes"}</strong></span>
          <span>Run ID <strong>{trainingStatus?.run_id ?? "—"}</strong></span>
          <span>Phase <strong>{(trainingStatus?.phase ?? "—").replace(/_/g, " ")}</strong></span>
          <span>Participating hospitals <strong>{trainingStatus?.hospitals ?? 0}</strong></span>
        </div>
        {trainingStatus?.started_at && (
          <p className="subtle-note">
            Started: {new Date(trainingStatus.started_at).toLocaleString()}
            {trainingStatus.finished_at
              ? ` · Finished: ${new Date(trainingStatus.finished_at).toLocaleString()}`
              : ""}
          </p>
        )}
      </section>

      {(trainingStatus?.mode ?? trainingMode) === "dp" &&
        <PrivacyPanel plan={trainingStatus?.privacy} updates={latestUpdates(history)} rounds={trainingStatus?.total_rounds ?? 0}/>}

      <NetworkPanel network={trainingStatus?.network ?? networkInfo?.network ?? null}
        updates={latestUpdates(history)} runtime={trainingStatus?.runtime ?? trainingRuntime}/>

      <section className="stats-grid">
        <MetricCard label="Current round"
          value={`${trainingStatus?.current_round ?? 0}/${trainingStatus?.total_rounds ?? 0}`}
          detail="Federated rounds"/>
        <MetricCard label="Validation accuracy"
          value={latest ? pct(latest.accuracy) : "—"}
          detail="Latest global validation"/>
        <MetricCard label="Validation F1"
          value={latest ? pct(latest.f1) : "—"}
          detail="Latest global validation"/>
        <MetricCard label="Participating hospitals"
          value={`${latest?.participating_hospitals ?? 0}/${trainingStatus?.hospitals ?? activeHospitals.length}`}
          detail="Simulated clients"/>
      </section>

      {history.length > 0 && <>
        <div className="charts-grid">
          <LineChart data={history} field="accuracy" label="Global validation accuracy" color="#24523f"/>
          <LineChart data={history} field="validation_loss" label="Global validation loss" color="#9a7b3c" max={0.8}/>
        </div>
        <section className="panel">
          <div className="panel-heading">
            <div><h2>Round history</h2><p>Validation metrics after each aggregation. ★ marks rounds that improved the kept (best) checkpoint.</p></div>
          </div>
          <div className="table-wrapper">
            <table className="hospital-table">
              <thead><tr><th>Round</th><th>Hospitals</th><th>Accuracy</th><th>Sensitivity</th><th>Specificity</th><th>ROC-AUC</th><th>Log loss</th><th>Val. loss</th><th>ε</th></tr></thead>
              <tbody>{history.map((r) => <tr key={r.round}>
                <td>{r.round === 0 ? "Initial" : r.round}{r.is_best ? " ★" : ""}</td>
                <td>{r.participating_hospitals ?? 0}/{trainingStatus?.hospitals ?? 3}</td>
                <td>{pct(r.accuracy)}</td><td>{pct(r.sensitivity ?? r.recall)}</td>
                <td>{pct(r.specificity)}</td><td>{pct(r.roc_auc)}</td>
                <td>{r.log_loss?.toFixed(4) ?? "—"}</td><td>{r.validation_loss.toFixed(4)}</td>
                <td>{r.max_epsilon ? r.max_epsilon.toFixed(2) : "—"}</td>
              </tr>)}</tbody>
            </table>
          </div>
        </section>
      </>}

      <section className="panel">
        <div className="panel-heading">
          <div><h2>Training logs</h2><p>Latest output from the coordinator and each hospital.</p></div>
          <span className="pill">{Object.keys(trainingLogs).length} log files</span>
        </div>
        {Object.entries(trainingLogs).length === 0
          ? <div className="empty-state">No training logs available.</div>
          : <div className="training-log-list">
              {Object.entries(trainingLogs).map(([name, content]) => (
                <details className="training-log" key={name}>
                  <summary>{name}</summary>
                  <pre>{content}</pre>
                </details>
              ))}
            </div>}
      </section>
      <p className="subtle-note">
        Validation metrics are not held-out test results. The hospitals are simulated on one machine from a single public dataset; this is for research, not clinical use.
      </p>
    </>;
  }

  function renderAnalytics() {
    if (!summary) return <section className="panel empty-state"><strong>Analytics unavailable</strong><span>Experiment comparison metrics could not be loaded.</span></section>;
    const withCi = (value: number | null | undefined, interval: [number, number] | null | undefined) => <>{pct(value)}<small className="hospital-subtitle">{interval ? ci(interval) : ""}</small></>;
    const cv = summary.cross_validation;
    return <>
      <ValidityNotice summary={summary}/>
      <ComparisonBars summary={summary}/>
      <section className="panel"><div className="panel-heading"><div><h2>Holdout test metrics</h2><p>Specimen-level, at each model's validation-selected threshold, with patient-level bootstrap 95% intervals</p></div></div>
        <div className="table-wrapper"><table className="hospital-table"><thead><tr><th>Model</th><th>Specimens</th><th>Threshold</th><th>Accuracy</th><th>Sensitivity</th><th>Specificity</th><th>F1-score</th><th>ROC-AUC</th></tr></thead>
          <tbody>{summary.comparison.map((row) => { const intervals: ConfidenceIntervals = row.ci95 ?? {}; return <tr key={row.model}><td>{methodLabel(row.model)}</td><td>{row.specimens}{row.patients ? ` (${row.patients} patients)` : ""}</td><td>{typeof row.threshold === "number" ? row.threshold.toFixed(3) : "0.5"}</td><td>{withCi(row.accuracy, intervals.accuracy)}</td><td>{withCi(row.recall, intervals.sensitivity)}</td><td>{withCi(row.specificity, intervals.specificity)}</td><td>{withCi(row.f1, intervals.f1)}</td><td>{withCi(row.roc_auc, intervals.roc_auc)}</td></tr>; })}</tbody></table></div>
      </section>
      <section className="panel"><div className="panel-heading"><div><h2>Patient-level cross-validation</h2><p>{cv ? `${cv.folds_run.length} of ${cv.num_folds} folds · seeds ${cv.seeds.join(", ")} · every specimen tested once per seed` : "Not run yet"}</p></div></div>
        {cv ? <><div className="table-wrapper"><table className="hospital-table"><thead><tr><th>Method</th><th>Pooled ROC-AUC (95% CI)</th><th>Per-fold AUC (mean ± sd)</th><th>Sensitivity</th><th>Specificity</th><th>ε (DP)</th></tr></thead>
          <tbody>{Object.entries(cv.methods).map(([name, m]) => { const pooled = m.pooled_by_seed[0]; const sd = m.per_fold_std.roc_auc; return <tr key={name}><td>{methodLabel(name)}</td><td>{withCi(pooled?.roc_auc, pooled?.ci95?.roc_auc)}</td><td>{pct(m.per_fold_mean.roc_auc)}{sd !== null && sd !== undefined ? ` ± ${(sd * 100).toFixed(1)}` : ""}</td><td>{pct(m.per_fold_mean.sensitivity)}</td><td>{pct(m.per_fold_mean.specificity)}</td><td>{m.max_epsilon ? m.max_epsilon.toFixed(2) : "—"}</td></tr>; })}</tbody></table></div>
          {cv.comparisons_vs_centralized.length > 0 && <p className="subtle-note">{cv.comparisons_vs_centralized.map((c) => `${methodLabel(c.method)} − centralized AUC: ${(c.mean_difference * 100).toFixed(1)} pts (95% CI ${(c.ci95[0] * 100).toFixed(1)} to ${(c.ci95[1] * 100).toFixed(1)})`).join(" · ")}. An interval that includes 0 means no detectable difference.</p>}</>
          : <div className="empty-state"><strong>No cross-validation results</strong><span>Run <code>python -m app.experiments.cross_validate</code> in backend/ to compare methods on all patients.</span></div>}
      </section>
    </>;
  }

  function renderOtherPage() {
    if (activePage === "Privacy center") return <PrivacyCenter run={latestDp} onTrain={() => setActivePage("Federated training")}/>;
    return <div className="prediction-layout">
    <section className="panel demo-gallery">
        <div className="panel-heading">
          <div>
            <h2>Sample image gallery</h2>
            <p>Explore nine held-out BreaKHis specimens and run model predictions.</p>
          </div>
          <span className="pill">{demoImages.length} samples</span>
        </div>

        {completedDemoResults.length > 0 && (
          <div className="demo-summary">
            <strong>
              {demoCorrectCount}/{completedDemoResults.length} correct
            </strong>
            <span>
              Session accuracy: {demoAccuracy.toFixed(2)}%
            </span>
            <small>
              {completedDemoResults.length} of {demoImages.length} samples evaluated
            </small>
          </div>
        )}

        <div className="demo-filters">
          <button
            className={demoFilter === "all" ? "primary-button" : "secondary-button"}
            onClick={() => setDemoFilter("all")}
          >
            All
          </button>
          <button
            className={demoFilter === "benign" ? "primary-button" : "secondary-button"}
            onClick={() => setDemoFilter("benign")}
          >
            Benign
          </button>
          <button
            className={demoFilter === "malignant" ? "primary-button" : "secondary-button"}
            onClick={() => setDemoFilter("malignant")}
          >
            Malignant
          </button>
        </div>

        {demoError && (
          <div className="feedback error-feedback">{demoError}</div>
        )}

        {demoImages.length === 0 ? (
          <div className="empty-state">
            Loading sample images…
          </div>
        ) : (
          <div className="demo-grid">
            {filteredDemoImages.map((image) => {
              const result = demoPredictions[image.specimen_id];
              const isBusy = demoBusy === image.specimen_id;

              return (
                <article className="demo-card" key={image.specimen_id}>
                  <img
                    src={getDemoImageUrl(image.image_url)}
                    alt={`Histopathology sample ${image.specimen_id}`}
                    className="demo-image"
                  />

                  <div className="demo-card-content">
                    <span className={`demo-label ${image.actual}`}>
                      Actual: {image.actual}
                    </span>

                    <h3>{image.specimen_id}</h3>

                    <p>Magnification: {image.magnification}</p>

                    <button
                      className="primary-button"
                      onClick={() => void handleDemoPrediction(image.specimen_id)}
                      disabled={isBusy || predictionModelReady === false}
                    >
                      {isBusy
                        ? "Analyzing…"
                        : result
                          ? "Run again"
                          : "Run prediction"}
                    </button>

                    {result && (
                      <div className="demo-result">
                        <div>
                          <span>Predicted</span>
                          <strong className={`prediction-class ${result.prediction}`}>
                            {result.prediction}
                          </strong>
                        </div>

                        <div>
                          <span>Confidence</span>
                          <strong>{pct(result.confidence)}</strong>
                        </div>

                        <div>
                          <span>Comparison</span>
                          <strong className={result.correct ? "service-ready" : "service-pending"}>
                            {result.correct ? "Correct" : "Incorrect"}
                          </strong>
                        </div>

                        <div className="probability-section">
                          <span>Class probabilities</span>

                          <div className="probability-item">
                            <div className="probability-heading">
                              <span>Benign</span>
                              <strong>{pct(result.probabilities.benign)}</strong>
                            </div>
                            <div className="probability-track">
                              <div
                                className="probability-fill benign-fill"
                                style={{ width: `${result.probabilities.benign * 100}%` }}
                              />
                            </div>
                          </div>

                          <div className="probability-item">
                            <div className="probability-heading">
                              <span>Malignant</span>
                              <strong>{pct(result.probabilities.malignant)}</strong>
                            </div>
                            <div className="probability-track">
                              <div
                                className="probability-fill malignant-fill"
                                style={{ width: `${result.probabilities.malignant * 100}%` }}
                              />
                            </div>
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        )}

        <p className="subtle-note">
          These samples come from held-out test patients and are for demonstration only.
          Single-image session accuracy is not the official specimen-level evaluation
          or a measure of clinical performance.
        </p>
      </section>
      <section className="panel prediction-panel">
        <div className="panel-heading"><div><h2>Analyze a histopathology image</h2><p>Upload one image to run inference with the served DenseNet121 checkpoint.</p></div><span className={`pill ${predictionModelReady ? "prediction-ready" : ""}`}>{predictionModelReady === null ? "Checking model" : predictionModelReady ? "Checkpoint found" : "Checkpoint unavailable"}</span></div>
        <div className="prediction-model-info"><strong>DenseNet121</strong><span>{predictionMessage || "Checking checkpoint status…"}</span></div>
        <form className="prediction-form" onSubmit={handlePredictionSubmit}>
          <label className="upload-label" htmlFor="prediction-image">Select an image (JPG, PNG, WEBP · max 10 MB)</label>
          <input id="prediction-image" type="file" accept="image/jpeg,image/png,image/webp" onChange={(event) => { setPredictionFile(event.target.files?.[0] ?? null); setPrediction(null); setError(""); }} />
          {predictionFile && <p className="selected-file">Selected: {predictionFile.name} · {(predictionFile.size / 1024 / 1024).toFixed(2)} MB</p>}
          <button className="primary-button" type="submit" disabled={!predictionFile || predictionBusy || predictionModelReady === false}>{predictionBusy ? "Analyzing image…" : "Run prediction"}</button>
        </form>
      </section>
      {prediction && <section className="panel prediction-result">
        <div className="panel-heading"><div><h2>Prediction result</h2><p>Model output for the uploaded image</p></div><span className={`prediction-class ${prediction.prediction}`}>{prediction.prediction}</span></div>
        <div className="prediction-confidence"><strong>{pct(prediction.confidence)}</strong><span>Model confidence for the predicted class</span></div>
        <div className="probability-row"><span>Benign</span><div className="bar-track"><div className="bar-fill centralized-fill" style={{width: `${prediction.probabilities.benign * 100}%`}}/></div><b>{pct(prediction.probabilities.benign)}</b></div>
        <div className="probability-row"><span>Malignant</span><div className="bar-track"><div className="bar-fill federated-fill" style={{width: `${prediction.probabilities.malignant * 100}%`}}/></div><b>{pct(prediction.probabilities.malignant)}</b></div>
        <p className="subtle-note">Predicted malignant when the malignant probability is at least {(prediction.threshold * 100).toFixed(1)}% (threshold chosen on validation for high sensitivity). {prediction.note}</p>
        {prediction.warnings.map((warning) => <div className="feedback error-feedback" key={warning}>{warning}</div>)}
        <p className="subtle-note">{prediction.disclaimer}</p><small className="subtle-note">Model: {prediction.model} · {prediction.checkpoint} · device: {prediction.device}</small>
      </section>}
      <section className="notice"><strong>Research-use limitation</strong><span>This model was evaluated on a small held-out cohort{summary?.experiment.test_specimens ? ` of ${summary.experiment.test_specimens} specimens` : ""}. Predictions are experimental outputs, not diagnoses. Do not upload identifiable patient information or use this tool for clinical decisions.</span></section>
    </div>;
  }

  const heading = pageTitle[activePage] ?? activePage;
  const navButton = (item: string) => <button className={`nav-item ${activePage === item ? "active" : ""}`} key={item} onClick={() => { setActivePage(item); setError(""); setSuccess(""); window.scrollTo({ top: 0 }); }}><Icon name={navIcon[item]} /><span>{item}</span><span className="nav-dot"/></button>;

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-icon"><Icon name="network" size={28}/></div><div><strong>Federated.</strong><span>Research workspace</span></div></div>
      <div className="study-card"><div className="study-icon"><Icon name="flask" size={16}/></div><div><strong>Breast cancer study</strong><span>BreaKHis · Local simulation</span></div></div>
      <div className="nav-label">Workspace</div>
      <nav>{workspaceNav.map(navButton)}</nav>
      <div className="nav-label">Governance</div>
      <nav>{governanceNav.map(navButton)}</nav>
      <div className="sidebar-footer"><span className={`status-dot ${apiState}`}/>{`API ${apiState}`}<small>Prototype v0.3.0</small></div>
    </aside>
    <main className="main-content">
      <header className="topbar"><div className="crumbs"><span>Workspace</span><Icon name="chevron" size={14}/><b>{activePage}</b></div><div className="topbar-right"><span className="env-chip"><i/>Local environment</span></div></header>
      <section className="page-heading"><div><p className="eyebrow">Breast cancer research</p><h1>{heading}</h1><p className="subtitle">{pageDescription[activePage]}</p></div><button className="refresh-button" onClick={() => void refreshAll()} disabled={refreshing}><span className={`btn-icon ${refreshing ? "spin" : ""}`}><Icon name="refresh" size={16}/></span>{refreshing ? "Refreshing…" : "Refresh data"}</button></section>
      {apiState === "offline" && <div className="banner" role="status"><Icon name="pulse" size={20}/><div><strong>Backend connection unavailable</strong><span>Your workspace is ready. Connect your FastAPI server to load live research data.</span></div></div>}
      <div className="page-view" key={activePage}>
      {activePage === "Overview" ? renderOverview() : activePage === "Hospitals" ? renderHospitals() : activePage === "Federated training" ? renderTraining() : activePage === "Analytics" ? renderAnalytics() : renderOtherPage()}
      </div>
      <footer>Federated Breast Cancer AI · Research prototype · Not for clinical diagnosis</footer>
    </main>
  </div>;
}
