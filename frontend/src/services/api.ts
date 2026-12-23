const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";

export type HealthResponse = { status: string; service: string };

export type Hospital = {
  id: number;
  hospital_code: string;
  name: string;
  city: string;
  country: string;
  dataset_name: string | null;
  is_active: boolean;
  created_at: string;
};

export type HospitalCreate = {
  hospital_code: string;
  name: string;
  city: string;
  country: string;
  dataset_name: string | null;
};

export type RoundMetric = {
  round: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number | null;
  validation_loss: number;
  participating_hospitals: number;
  sensitivity?: number;
  specificity?: number | null;
  log_loss?: number;
  selected_threshold?: number;
  is_best?: boolean;
  max_epsilon?: number | null;
  hospital_updates?: HospitalUpdate[];
};

/** What one hospital sent to the coordinator in a round: weights + a few numbers. */
export type HospitalUpdate = {
  hospital_id: number;
  hospital_name: string;
  examples: number;
  update_mb: number;
  train_loss?: number;
  epsilon?: number;
  target_epsilon?: number;
};

/** Privacy parameters of a DP run, fixed before training starts. */
export type PrivacyPlan = {
  privacy_unit: string;
  target_epsilon: number;
  delta: number;
  noise_multiplier: number;
  max_grad_norm: number;
  sample_rate: number;
  local_steps: number;
  total_steps: number;
  learning_rate: number;
};

export type ParticipantData = {
  folder: string;
  patients: number;
  slides: number;
  images: number;
  patients_by_class: Partial<Record<"benign" | "malignant", number>>;
  slides_by_class: Partial<Record<"benign" | "malignant", number>>;
};

export type SimulatedHospital = ParticipantData & { id: number; name: string; partition: string };

export type SimulatedNetwork = {
  partition: string;
  num_hospitals: number;
  storage?: string;
  created_at?: string;
  hospitals: SimulatedHospital[];
  server: ParticipantData;
};

export type Runtime = "process" | "docker";

export type NetworkInfo = {
  network: SimulatedNetwork | null;
  docker: { available: boolean; image: boolean; detail: string | null; version?: string };
  max_hospitals: number;
  runtimes: Runtime[];
};

export type ConfidenceIntervals = Partial<Record<
  "accuracy" | "sensitivity" | "specificity" | "precision" | "f1" | "roc_auc",
  [number, number] | null
>>;

export type ModelComparison = {
  model: string;
  specimens: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number | null;
  specificity?: number | null;
  patients?: number | null;
  threshold?: number | string | null;
  ci95?: ConfidenceIntervals;
  warnings?: string[];
};

export type CrossValidationMethod = {
  per_fold_mean: Record<string, number>;
  per_fold_std: Record<string, number | null>;
  folds: number;
  seeds: number;
  max_epsilon: number | null;
  pooled_by_seed: Array<{ specimens: number; patients?: number; roc_auc: number | null; ci95: ConfidenceIntervals }>;
};

export type CrossValidationSummary = {
  num_folds: number;
  folds_run: number[];
  seeds: number[];
  methods: Record<string, CrossValidationMethod>;
  comparisons_vs_centralized: Array<{
    method: string;
    seed: number;
    mean_difference: number;
    ci95: [number, number];
    probability_first_better: number;
  }>;
};

export type Partition = "iid" | "label_skew" | "feature_skew";
export type TrainingMode = "standard" | "dp";

export type ExperimentSummary = {
  experiment: {
    name: string;
    status: string;
    algorithm: string;
    rounds_completed: number;
    configured_rounds: number;
    warmup_rounds?: number;
    local_epochs: number;
    participating_hospitals: number;
    total_hospitals: number;
    test_specimens: number | null;
    checkpoint: string | null;
    checkpoint_source?: string;
    note: string;
  };
  validity: {
    current_split_version: string;
    results_split_version: string | null;
    trustworthy: boolean;
    warnings: string[];
  };
  rounds: RoundMetric[];
  comparison: ModelComparison[];
  cross_validation: CrossValidationSummary | null;
  centralized_training_history: Array<Record<string, string | number>>;
  artifacts_available: Record<string, boolean>;
};

async function handleResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new Error(error?.detail ?? `Request failed with HTTP ${response.status}`);
  }
  return response.json() as Promise<T>;
}

export async function getApiHealth(): Promise<HealthResponse> {
  return handleResponse<HealthResponse>(await fetch(`${API_BASE_URL}/api/v1/health`));
}

export async function getHospitals(): Promise<Hospital[]> {
  return handleResponse<Hospital[]>(await fetch(`${API_BASE_URL}/api/v1/hospitals/`));
}

export async function createHospital(hospital: HospitalCreate): Promise<Hospital> {
  return handleResponse<Hospital>(await fetch(`${API_BASE_URL}/api/v1/hospitals/`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(hospital),
  }));
}

export async function deleteHospital(hospitalId: number): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/api/v1/hospitals/${hospitalId}`, { method: "DELETE" });
  if (!response.ok) await handleResponse(response);
}

export async function updateHospitalStatus(hospitalId: number, isActive: boolean): Promise<Hospital> {
  const params = new URLSearchParams({ is_active: String(isActive) });
  return handleResponse<Hospital>(await fetch(`${API_BASE_URL}/api/v1/hospitals/${hospitalId}/status?${params}`, { method: "PATCH" }));
}

export async function getExperimentSummary(): Promise<ExperimentSummary> {
  return handleResponse<ExperimentSummary>(await fetch(`${API_BASE_URL}/api/v1/experiments/summary`));
}


export type PredictionResponse = {
  prediction: "benign" | "malignant";
  confidence: number;
  probabilities: {
    benign: number;
    malignant: number;
  };
  model: string;
  device: string;
  disclaimer: string;
  threshold: number;
  images: number;
  checkpoint: string;
  warnings: string[];
  note: string;
};

export async function predictImage(file: File): Promise<PredictionResponse> {
  const formData = new FormData();
  formData.append("file", file);
  return handleResponse<PredictionResponse>(
    await fetch(`${API_BASE_URL}/api/v1/predictions/predict`, {
      method: "POST",
      body: formData,
    })
  );
}

export async function getPredictionModelStatus(): Promise<{ available: boolean; model: string; device: string; message: string }> {
  return handleResponse(await fetch(`${API_BASE_URL}/api/v1/predictions/status`));
}

export type DemoImage = {
  specimen_id: string;
  actual: "benign" | "malignant";
  magnification: string;
  image_name: string;
  image_url: string;
};

export type DemoPredictionResponse = PredictionResponse & {
  specimen_id: string;
  actual: "benign" | "malignant";
  correct: boolean;
  magnification: string;
};

export async function getDemoImages(): Promise<DemoImage[]> {
  return handleResponse<DemoImage[]>(
    await fetch(`${API_BASE_URL}/api/v1/predictions/demo-images`)
  );
}

export async function predictDemoImage(
  specimenId: string
): Promise<DemoPredictionResponse> {
  return handleResponse<DemoPredictionResponse>(
    await fetch(
      `${API_BASE_URL}/api/v1/predictions/demo-images/${encodeURIComponent(specimenId)}/predict`,
      { method: "POST" }
    )
  );
}

export function getDemoImageUrl(path: string): string {
  return `${API_BASE_URL}${path}`;
}


export type TrainingStatus = {
  status: string;
  phase: string;
  current_round: number;
  total_rounds: number;
  hospitals: number;
  started_at: string | null;
  finished_at: string | null;
  error: string | null;
  run_id: string | null;
  partition?: Partition | "non_iid";
  mode?: TrainingMode;
  runtime?: Runtime;
  network?: SimulatedNetwork | null;
  warnings?: string[];
  privacy?: PrivacyPlan;
  latest_metrics: RoundMetric | null;
  round_history: RoundMetric[];
};

export type TrainingLogs = {
  logs: Record<string, string>;
  message: string | null;
};

export async function getTrainingStatus(): Promise<TrainingStatus> {
  return handleResponse<TrainingStatus>(
    await fetch(`${API_BASE_URL}/api/v1/training/status`)
  );
}

export async function getTrainingNetwork(): Promise<NetworkInfo> {
  return handleResponse<NetworkInfo>(
    await fetch(`${API_BASE_URL}/api/v1/training/network`)
  );
}

export type DpRunSummary = {
  run_id: string;
  finished_at: string | null;
  completed: boolean;
  rounds: number;
  planned_rounds: number | null;
  hospitals: string[];
  runtime: string | null;
  epsilon_spent: number | null;
  target_epsilon: number | null;
  delta: number | null;
  noise_multiplier: number | null;
  best_round: number | null;
  validation_auc: number | null;
  validation_accuracy: number | null;
  validation_sensitivity: number | null;
  validation_specificity: number | null;
};

export async function getLatestDpRun(): Promise<DpRunSummary | null> {
  const body = await handleResponse<{ run: DpRunSummary | null }>(
    await fetch(`${API_BASE_URL}/api/v1/training/dp/latest`)
  );
  return body.run;
}

export async function startTraining(
  partition: Partition = "iid",
  mode: TrainingMode = "standard",
  runtime: Runtime = "process"
): Promise<unknown> {
  // Every active hospital on the Hospitals page takes part.
  const params = new URLSearchParams({ partition, mode, runtime });
  return handleResponse(
    await fetch(
      `${API_BASE_URL}/api/v1/training/start?${params}`,
      { method: "POST" }
    )
  );
}

export async function stopTraining(): Promise<unknown> {
  return handleResponse(
    await fetch(`${API_BASE_URL}/api/v1/training/stop`, { method: "POST" })
  );
}

export async function getTrainingLogs(lines = 100): Promise<TrainingLogs> {
  return handleResponse<TrainingLogs>(
    await fetch(`${API_BASE_URL}/api/v1/training/logs?lines=${lines}`)
  );
}
