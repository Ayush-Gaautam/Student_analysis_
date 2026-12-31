const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const predictHandler = require("../api/predict.js");

const featureColumns = [
  "total_actions",
  "unique_targets",
  "avg_time_gap",
  "exam_attempt_rate",
  "graph_in_degree",
  "graph_out_degree",
  "final_score"
];
const datasetPath = path.join(process.cwd(), "data", "student_features.csv");
const csv = fs.readFileSync(datasetPath, "utf8");
const csvLines = csv.trim().split(/\r?\n/);
const headers = csvLines[0].split(",");

function getFirstStudent() {
  const values = csvLines[1].split(",");
  const student = Object.fromEntries(headers.map((name, index) => [name, Number(values[index])]));
  const features = Object.fromEntries(featureColumns.map(name => [name, student[name]]));
  return { student, features };
}

function invoke(body, method = "POST") {
  const res = {
    statusCode: 200,
    headers: {},
    setHeader(name, value) {
      this.headers[name] = value;
    },
    status(code) {
      this.statusCode = code;
      return this;
    },
    json(value) {
      this.body = value;
      return this;
    }
  };

  predictHandler({ method, body }, res);
  return res;
}

test("predicts existing learners with an out-of-fold model and reports validation metrics", () => {
  const { student, features } = getFirstStudent();
  const res = invoke({ studentId: student.student_id, features });

  assert.equal(res.statusCode, 200);
  assert.equal(res.body.validationMode, "cross-validated");
  assert.ok(res.body.trainedSamples < res.body.datasetSamples);
  assert.equal(res.body.datasetSamples, csvLines.length - 1);
  assert.equal(
    res.body.prediction,
    res.body.dropoutProbability >= res.body.decisionThreshold ? 1 : 0
  );
  assert.ok(res.body.validationMetrics.accuracy >= 0 && res.body.validationMetrics.accuracy <= 1);
  assert.equal(res.headers["Cache-Control"], "no-store");
});

test("uses the full-data model for an unseen learner and reuses a fit for the same dataset", () => {
  const { student, features } = getFirstStudent();
  const known = invoke({ studentId: student.student_id, features });
  const repeated = invoke({ studentId: student.student_id, features });
  const unseenId = Math.max(...csvLines.slice(1).map(line => Number(line.split(",")[0]))) + 1;
  const unseen = invoke({ studentId: unseenId, features });

  assert.equal(repeated.body.trainedAt, known.body.trainedAt);
  assert.equal(unseen.body.validationMode, "full-data");
  assert.equal(unseen.body.trainedSamples, unseen.body.datasetSamples);
  assert.equal(unseen.body.datasetVersion, known.body.datasetVersion);
});

test("rejects invalid feature data and unsupported methods", () => {
  const invalidFeatures = Object.fromEntries(featureColumns.map(name => [name, 1]));
  invalidFeatures.total_actions = "";

  assert.equal(invoke({ studentId: 1, features: invalidFeatures }).statusCode, 400);
  assert.equal(invoke({ studentId: 1.5, features: getFirstStudent().features }).statusCode, 400);
  assert.equal(invoke({}, "GET").statusCode, 405);
});

test("refits the cached models when the dataset content changes", () => {
  const { student, features } = getFirstStudent();
  const initial = invoke({ studentId: student.student_id, features }).body;
  const firstRow = csvLines[1].split(",");
  const highestStudentId = Math.max(...csvLines.slice(1).map(line => Number(line.split(",")[0])));
  firstRow[0] = String(highestStudentId + 1);
  const updatedCsv = `${csv.trimEnd()}\n${firstRow.join(",")}\n`;
  const originalReadFileSync = fs.readFileSync;

  try {
    fs.readFileSync = function (filePath, ...args) {
      if (path.resolve(filePath) === datasetPath) return updatedCsv;
      return originalReadFileSync.call(this, filePath, ...args);
    };

    const updated = invoke({ studentId: student.student_id, features }).body;
    assert.notEqual(updated.datasetVersion, initial.datasetVersion);
    assert.equal(updated.datasetSamples, initial.datasetSamples + 1);
  } finally {
    fs.readFileSync = originalReadFileSync;
  }
});
