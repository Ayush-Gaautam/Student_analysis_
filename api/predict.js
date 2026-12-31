const crypto = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");

const FEATURE_COLUMNS = [
  "total_actions",
  "unique_targets",
  "avg_time_gap",
  "exam_attempt_rate",
  "graph_in_degree",
  "graph_out_degree",
  "final_score"
];
const DECISION_THRESHOLD = 0.35;

const DATASET_PATH = path.join(process.cwd(), "data", "student_features.csv");
let cachedModel = null;

function readTrainingRows(csv) {
  const lines = csv.trim().split(/\r?\n/);
  const headers = lines.shift().split(",").map(value => value.trim());
  const indexes = Object.fromEntries(headers.map((name, index) => [name, index]));
  const requiredColumns = ["student_id", ...FEATURE_COLUMNS, "dropout"];

  if (requiredColumns.some(name => indexes[name] === undefined)) {
    throw new Error("The learner feature CSV is missing required model columns.");
  }

  const seenStudentIds = new Set();
  const rows = lines.filter(line => line.trim()).map((line, rowIndex) => {
    const values = line.split(",");
    const studentIdValue = values[indexes.student_id]?.trim() || "";
    const featureValues = FEATURE_COLUMNS.map(name => values[indexes[name]]?.trim() || "");
    const labelValue = values[indexes.dropout]?.trim() || "";
    const studentId = Number(studentIdValue);
    const features = featureValues.map(Number);
    const label = Number(labelValue);

    if (
      !Number.isSafeInteger(studentId) ||
      featureValues.some(value => value === "") ||
      !features.every(Number.isFinite) ||
      labelValue === "" ||
      (label !== 0 && label !== 1) ||
      seenStudentIds.has(studentId)
    ) {
      throw new Error(`Invalid learner feature data on CSV row ${rowIndex + 2}.`);
    }
    seenStudentIds.add(studentId);

    return { studentId, features, label };
  });

  if (rows.length < 2 || new Set(rows.map(row => row.label)).size < 2) {
    throw new Error("The learner feature CSV must contain examples from both classes.");
  }

  return rows;
}

function sigmoid(value) {
  if (value > 35) return 1;
  if (value < -35) return 0;
  return 1 / (1 + Math.exp(-value));
}

function fitLogisticModel(rows, datasetVersion) {
  const featureCount = FEATURE_COLUMNS.length;
  const means = Array(featureCount).fill(0);
  const scales = Array(featureCount).fill(0);

  for (const row of rows) {
    row.features.forEach((value, index) => {
      means[index] += value;
    });
  }
  means.forEach((_, index) => {
    means[index] /= rows.length;
  });

  for (const row of rows) {
    row.features.forEach((value, index) => {
      scales[index] += (value - means[index]) ** 2;
    });
  }
  scales.forEach((_, index) => {
    scales[index] = Math.sqrt(scales[index] / rows.length) || 1;
  });

  const weights = Array(featureCount + 1).fill(0);
  const learningRate = 0.1;
  const iterations = 500;
  const regularization = 0.001;

  for (let iteration = 0; iteration < iterations; iteration += 1) {
    const gradients = Array(featureCount + 1).fill(0);

    for (const row of rows) {
      let score = weights[0];
      row.features.forEach((value, index) => {
        score += weights[index + 1] * ((value - means[index]) / scales[index]);
      });
      const error = sigmoid(score) - row.label;
      gradients[0] += error;
      row.features.forEach((value, index) => {
        gradients[index + 1] += error * ((value - means[index]) / scales[index]);
      });
    }

    weights.forEach((weight, index) => {
      const penalty = index === 0 ? 0 : regularization * weight;
      weights[index] -= learningRate * (gradients[index] / rows.length + penalty);
    });
  }

  return {
    weights,
    means,
    scales,
    datasetVersion,
    trainedSamples: rows.length,
    trainedAt: new Date().toISOString()
  };
}

function trainModel(csv, datasetVersion) {
  const rows = readTrainingRows(csv);
  const classCounts = [0, 0];
  rows.forEach(row => {
    classCounts[row.label] += 1;
  });
  const smallestClassCount = Math.min(...classCounts);
  const foldCount = smallestClassCount >= 2 ? Math.min(5, smallestClassCount) : 0;
  const foldByStudentId = new Map();
  const classFoldCounts = [0, 0];

  if (foldCount >= 2) {
    rows.forEach(row => {
      const fold = classFoldCounts[row.label] % foldCount;
      classFoldCounts[row.label] += 1;
      foldByStudentId.set(row.studentId, fold);
    });
  }

  const foldModels = [];
  for (let fold = 0; fold < foldCount; fold += 1) {
    const trainingRows = rows.filter(row => foldByStudentId.get(row.studentId) !== fold);
    foldModels.push(fitLogisticModel(trainingRows, datasetVersion));
  }

  return {
    datasetVersion,
    datasetSamples: rows.length,
    foldCount,
    foldByStudentId,
    foldModels,
    validationMetrics: foldCount >= 2
      ? evaluateCrossValidation(rows, foldByStudentId, foldModels)
      : null,
    fullModel: fitLogisticModel(rows, datasetVersion)
  };
}

function getModel() {
  const csv = fs.readFileSync(DATASET_PATH, "utf8");
  const datasetVersion = crypto.createHash("sha256").update(csv).digest("hex").slice(0, 16);

  if (!cachedModel || cachedModel.datasetVersion !== datasetVersion) {
    cachedModel = trainModel(csv, datasetVersion);
  }

  return cachedModel;
}

function predict(model, features) {
  let score = model.weights[0];
  features.forEach((value, index) => {
    score += model.weights[index + 1] * ((value - model.means[index]) / model.scales[index]);
  });
  const dropoutProbability = sigmoid(score);

  return {
    prediction: dropoutProbability >= DECISION_THRESHOLD ? 1 : 0,
    dropoutProbability: Number(dropoutProbability.toFixed(6)),
    decisionThreshold: DECISION_THRESHOLD
  };
}

function evaluateCrossValidation(rows, foldByStudentId, foldModels) {
  let truePositive = 0;
  let falsePositive = 0;
  let trueNegative = 0;
  let falseNegative = 0;

  for (const row of rows) {
    const fold = foldByStudentId.get(row.studentId);
    const prediction = predict(foldModels[fold], row.features).prediction;
    if (prediction === 1 && row.label === 1) truePositive += 1;
    else if (prediction === 1) falsePositive += 1;
    else if (row.label === 1) falseNegative += 1;
    else trueNegative += 1;
  }

  const precision = truePositive / (truePositive + falsePositive || 1);
  const recall = truePositive / (truePositive + falseNegative || 1);
  const accuracy = (truePositive + trueNegative) / rows.length;

  return {
    accuracy: Number(accuracy.toFixed(4)),
    precision: Number(precision.toFixed(4)),
    recall: Number(recall.toFixed(4)),
    f1Score: Number((2 * precision * recall / (precision + recall || 1)).toFixed(4)),
    confusionMatrix: [[trueNegative, falsePositive], [falseNegative, truePositive]]
  };
}

function sendError(res, statusCode, message) {
  return res.status(statusCode).json({ error: message });
}

module.exports = function predictHandler(req, res) {
  res.setHeader("Cache-Control", "no-store");

  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    return sendError(res, 405, "Use POST with a learner feature object.");
  }

  try {
    const body = typeof req.body === "string" ? JSON.parse(req.body) : req.body;
    const features = body && body.features;

    if (!features || typeof features !== "object" || Array.isArray(features)) {
      return sendError(res, 400, "Request body must include a features object.");
    }

    const values = FEATURE_COLUMNS.map(name => features[name]);
    if (!values.every(value => typeof value === "number" && Number.isFinite(value))) {
      return sendError(res, 400, "All seven numeric learner features are required.");
    }

    const studentId = body.studentId;
    if (studentId !== undefined && !Number.isSafeInteger(studentId)) {
      return sendError(res, 400, "studentId must be a safe integer when provided.");
    }

    const dataset = getModel();
    const fold = studentId === undefined ? undefined : dataset.foldByStudentId.get(studentId);
    const model = fold === undefined ? dataset.fullModel : dataset.foldModels[fold];
    return res.status(200).json({
      model: "Live Logistic Regression",
      validationMode: fold === undefined ? "full-data" : "cross-validated",
      ...predict(model, values),
      datasetVersion: dataset.datasetVersion,
      trainedSamples: model.trainedSamples,
      datasetSamples: dataset.datasetSamples,
      foldCount: dataset.foldCount,
      validationMetrics: dataset.validationMetrics,
      trainedAt: model.trainedAt
    });
  } catch (error) {
    if (error instanceof SyntaxError) {
      return sendError(res, 400, "Request body must be valid JSON.");
    }

    console.error("Live prediction API failed:", error);
    return sendError(res, 500, "Could not train or run the live prediction model.");
  }
};
