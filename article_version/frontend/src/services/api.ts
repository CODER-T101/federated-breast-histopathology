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
  roc_auc: number;
  validation_loss: number;
  participating_hospitals: number;
};

export type ModelComparison = {
  model: string;
  specimens: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
};

export type ExperimentSummary = {
  experiment: {
    name: string;
    status: string;
    algorithm: string;
    rounds_completed: number;
    configured_rounds: number;
    local_epochs: number;
    participating_hospitals: number;
    total_hospitals: number;
    test_specimens: number;
    checkpoint: string;
    note: string;
  };
  rounds: RoundMetric[];
  comparison: ModelComparison[];
  centralized_training_history: Array<Record<string, string | number>>;
  centralized_test: Record<string, string | number> | null;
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
  partition?: "iid" | "non_iid";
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

export async function startTraining(
  partition: "iid" | "non_iid" = "iid"
): Promise<unknown> {
  return handleResponse(
    await fetch(
      `${API_BASE_URL}/api/v1/training/start?partition=${partition}`,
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
