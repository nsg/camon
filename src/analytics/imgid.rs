//! imgid CPU object-detection client.
//!
//! imgid runs several detectors on each frame and stores the frame for its own comparison UI.
//! camon uses it two ways: as the detection backend, taking one model's result as the verdict,
//! or as a comparison sink that sees the frames another backend sees and decides nothing.

use serde::Deserialize;

use super::detector::{validate_bbox, Detection, FrameDetectResult};

/// TCP connect timeout. A down or unreachable server fails in seconds instead
/// of eating the whole request timeout.
const CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// Client for an imgid detection service.
pub struct ImgidClient {
    client: reqwest::Client,
    base_url: String,
    model: String,
    configured_model: Option<String>,
    threshold: Option<f32>,
    max_detections: usize,
    /// The configured allowlist, lowercased.
    allowed_classes: Vec<String>,
}

#[derive(Deserialize)]
struct DetectResponse {
    #[serde(default)]
    id: Option<String>,
    results: Vec<ModelResult>,
}

#[derive(Deserialize)]
struct ModelResult {
    model: String,
    #[serde(default)]
    detections: Vec<RawDetection>,
    #[serde(default)]
    timing_ms: Option<Timing>,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Deserialize)]
struct RawDetection {
    class: String,
    confidence: f32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

#[derive(Deserialize)]
struct Timing {
    total: Option<f64>,
}

#[derive(Deserialize)]
struct ApiError {
    error: String,
}

#[derive(Deserialize)]
struct HealthResponse {
    status: String,
    #[serde(default)]
    models: Vec<CatalogEntry>,
}

#[derive(Deserialize)]
struct CatalogEntry {
    name: String,
    #[serde(default)]
    default: bool,
    #[serde(default)]
    status: String,
    #[serde(default)]
    error: Option<String>,
}

/// What one model made of a frame submitted for comparison.
#[derive(Debug)]
pub struct ComparisonResult {
    pub model: String,
    pub detections: usize,
    pub total_ms: Option<f64>,
    pub error: Option<String>,
}

impl ImgidClient {
    /// Build a client for an imgid service and its optional request overrides.
    pub fn new(
        base_url: &str,
        model: Option<&str>,
        timeout_secs: u64,
        threshold: Option<f32>,
        max_detections: usize,
        allowed_classes: Vec<String>,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(timeout_secs))
            .connect_timeout(CONNECT_TIMEOUT)
            .build()?;
        let configured_model = model.map(str::to_string);
        let model = configured_model
            .clone()
            .unwrap_or_else(|| "default".to_string());
        let allowed_classes = allowed_classes
            .into_iter()
            .map(|class| class.to_lowercase())
            .collect();

        Ok(Self {
            client,
            base_url: base_url.trim_end_matches('/').to_string(),
            model,
            configured_model,
            threshold,
            max_detections,
            allowed_classes,
        })
    }

    /// Configured model name, or `"default"` when imgid's first default model decides.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// The class allowlist sent to imgid and enforced again on its response.
    pub fn allowed_classes(&self) -> &[String] {
        &self.allowed_classes
    }

    /// Detect objects in one JPEG-encoded frame and return the configured model's verdict
    /// (or the first result when no model is configured). `source` tags the stored frame.
    pub async fn detect_jpeg(
        &self,
        jpeg: &[u8],
        source: &str,
    ) -> Result<FrameDetectResult, Box<dyn std::error::Error + Send + Sync>> {
        let mut query = vec![
            ("classes", self.allowed_classes.join(",")),
            ("max_detections", self.max_detections.to_string()),
            ("source", source.to_string()),
        ];
        if let Some(threshold) = self.threshold {
            query.push(("threshold", threshold.to_string()));
        }
        if let Some(model) = &self.configured_model {
            query.push(("models", model.clone()));
        }
        let (body, parsed) = self.post(jpeg, &query).await?;

        let index = match &self.configured_model {
            Some(model) => parsed.results.iter().position(|r| r.model == *model),
            None => (!parsed.results.is_empty()).then_some(0),
        };
        let Some(index) = index else {
            return Err(format!(
                "imgid response has no result for model {}",
                self.configured_model.as_deref().unwrap_or("(any)")
            )
            .into());
        };
        let result = parsed.results.into_iter().nth(index).expect("index found");
        if let Some(error) = result.error {
            return Err(format!("imgid model {} failed: {error}", result.model).into());
        }
        tracing::debug!(
            frame = parsed.id.as_deref(),
            model = %result.model,
            total_ms = result.timing_ms.as_ref().and_then(|t| t.total),
            "imgid inference timing"
        );

        Ok(FrameDetectResult {
            detections: self.validate(result.detections),
            raw_response: body,
            model: result.model,
        })
    }

    /// Submit one frame to every model imgid runs by default, for its comparison UI. Only the
    /// class allowlist and the source tag are sent: score floors and limits stay imgid's, so its
    /// threshold sweeps see the candidates it would see from any other client.
    pub async fn submit_for_comparison(
        &self,
        jpeg: &[u8],
        source: &str,
    ) -> Result<Vec<ComparisonResult>, Box<dyn std::error::Error + Send + Sync>> {
        let query = [
            ("classes", self.allowed_classes.join(",")),
            ("source", source.to_string()),
        ];
        let (_, parsed) = self.post(jpeg, &query).await?;
        Ok(parsed
            .results
            .into_iter()
            .map(|result| ComparisonResult {
                model: result.model,
                detections: result.detections.len(),
                total_ms: result.timing_ms.and_then(|t| t.total),
                error: result.error,
            })
            .collect())
    }

    async fn post(
        &self,
        jpeg: &[u8],
        query: &[(&str, String)],
    ) -> Result<(String, DetectResponse), Box<dyn std::error::Error + Send + Sync>> {
        let mut url = reqwest::Url::parse(&format!("{}/v1/detect", self.base_url))?;
        url.query_pairs_mut()
            .extend_pairs(query.iter().map(|(key, value)| (*key, value.as_str())));
        let response = self
            .client
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "image/jpeg")
            .body(jpeg.to_vec())
            .send()
            .await?;
        let status = response.status();
        let body = response.text().await?;
        if !status.is_success() {
            let message = serde_json::from_str::<ApiError>(&body)
                .map(|error| error.error)
                .unwrap_or(body);
            return Err(format!("imgid API error {status}: {message}").into());
        }
        let parsed = serde_json::from_str(&body)?;
        Ok((body, parsed))
    }

    fn validate(&self, raw: Vec<RawDetection>) -> Vec<Detection> {
        let mut detections = Vec::new();
        for raw in raw {
            let class_name = raw.class.to_lowercase();
            if !self.allowed_classes.contains(&class_name) {
                tracing::debug!(class = %raw.class, "dropping detection with class outside allowlist");
                continue;
            }
            if !raw.confidence.is_finite() || !(0.0..=1.0).contains(&raw.confidence) {
                tracing::debug!(class = %class_name, confidence = raw.confidence,
                    "dropping detection with nonsensical confidence");
                continue;
            }
            let bbox = validate_bbox(raw.x, raw.y, raw.w, raw.h);
            if bbox.is_none() {
                tracing::debug!(class = %class_name, x = raw.x, y = raw.y, w = raw.w, h = raw.h,
                    "dropping detection with nonsensical bounding box");
                continue;
            }
            detections.push(Detection {
                class_name,
                confidence: raw.confidence,
                bbox,
            });
            if detections.len() == self.max_detections {
                break;
            }
        }
        detections
    }

    /// Check service health and, when configured, that the selected model is in imgid's
    /// catalog. Failures are warnings so an unavailable imgid never prevents camon from
    /// recording. `/healthz` answers 503 with the catalog while models warm up, so the body is
    /// read whatever the status.
    pub async fn check_ready(&self) {
        let health_url = format!("{}/healthz", self.base_url);
        let health = match self.client.get(&health_url).send().await {
            Ok(response) => response.json::<HealthResponse>().await,
            Err(error) => {
                tracing::warn!(url = %self.base_url, error = %error,
                    "imgid server is unreachable; requests will fail until it is up");
                return;
            }
        };
        let health = match health {
            Ok(health) => health,
            Err(error) => {
                tracing::warn!(url = %self.base_url, error = %error,
                    "could not parse imgid /healthz response");
                return;
            }
        };
        let defaults: Vec<&str> = health
            .models
            .iter()
            .filter(|model| model.default)
            .map(|model| model.name.as_str())
            .collect();
        if health.status == "ready" {
            tracing::info!(url = %self.base_url, default_models = ?defaults, "imgid ready");
        } else {
            tracing::warn!(url = %self.base_url, status = %health.status,
                "imgid is not ready yet; requests will fail until its models are warm");
        }

        let Some(configured_model) = &self.configured_model else {
            return;
        };
        match health.models.iter().find(|m| m.name == *configured_model) {
            Some(model) if model.status == "ready" => {
                tracing::info!(url = %self.base_url, model = %model.name, "imgid model ready")
            }
            Some(model) => tracing::warn!(
                url = %self.base_url,
                model = %model.name,
                status = %model.status,
                error = model.error.as_deref(),
                "configured imgid model is not ready; object detection fails until it is"
            ),
            None => {
                let available: Vec<&str> = health.models.iter().map(|m| m.name.as_str()).collect();
                tracing::warn!(
                    url = %self.base_url,
                    model = %configured_model,
                    available = ?available,
                    "configured model is NOT in imgid's catalog — object detection will fail until it is configured there"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use axum::body::Bytes;
    use axum::extract::{Query, State};
    use axum::http::{header, HeaderMap, StatusCode};
    use axum::routing::post;
    use axum::{Json, Router};

    use super::*;

    async fn serve(app: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        format!("http://{address}")
    }

    fn client(url: &str, model: Option<&str>) -> ImgidClient {
        ImgidClient::new(
            url,
            model,
            5,
            None,
            15,
            vec!["person".to_string(), "car".to_string()],
        )
        .unwrap()
    }

    fn two_models() -> serde_json::Value {
        serde_json::json!({
            "id": "20261220T215713123Z-000042",
            "image": {"width": 640, "height": 360, "bytes": 1234},
            "results": [
                {"model": "rfdetr-small", "kind": "onnx",
                 "detections": [
                    {"class":"person", "confidence":0.91, "x":0.41, "y":0.22, "w":0.09, "h":0.31},
                    {"class":"cat", "confidence":0.9, "x":0.1, "y":0.1, "w":0.2, "h":0.2}
                 ],
                 "timing_ms": {"preprocess":2.4, "inference":251.2, "postprocess":0.3, "total":255.5},
                 "error": null},
                {"model": "yolo26s", "kind": "onnx",
                 "detections": [
                    {"class":"car", "confidence":0.7, "x":0.5, "y":0.5, "w":0.2, "h":0.2}
                 ],
                 "timing_ms": {"preprocess":1.0, "inference":90.0, "postprocess":0.2, "total":91.2},
                 "error": null}
            ],
            "timing_ms": {"decode": 9.8, "queue": 0.1, "total": 360.0}
        })
    }

    #[tokio::test]
    async fn the_configured_models_result_is_the_verdict() {
        let app = Router::new().route("/v1/detect", post(|| async { Json(two_models()) }));
        let result = client(&serve(app).await, Some("yolo26s"))
            .detect_jpeg(b"jpeg", "front")
            .await
            .unwrap();

        assert_eq!(result.model, "yolo26s");
        assert_eq!(result.detections.len(), 1);
        assert_eq!(result.detections[0].class_name, "car");
        assert!(result.raw_response.contains("rfdetr-small"));
    }

    #[tokio::test]
    async fn without_a_model_the_first_result_decides_and_is_validated() {
        let app = Router::new().route("/v1/detect", post(|| async { Json(two_models()) }));
        let result = client(&serve(app).await, None)
            .detect_jpeg(b"jpeg", "front")
            .await
            .unwrap();

        assert_eq!(result.model, "rfdetr-small");
        assert_eq!(result.detections.len(), 1, "cat is outside the allowlist");
        assert_eq!(result.detections[0].class_name, "person");
    }

    #[tokio::test]
    async fn a_failed_or_missing_model_is_an_error() {
        let app = Router::new().route(
            "/v1/detect",
            post(|| async {
                Json(serde_json::json!({"results": [
                    {"model":"coral-yolov9s", "kind":"tpue", "detections":[], "error":"timed out"}
                ]}))
            }),
        );
        let url = serve(app).await;

        let failed = client(&url, Some("coral-yolov9s"))
            .detect_jpeg(b"jpeg", "front")
            .await
            .unwrap_err();
        assert!(failed.to_string().contains("timed out"), "{failed}");

        let missing = client(&url, Some("rfdetr-nano"))
            .detect_jpeg(b"jpeg", "front")
            .await
            .unwrap_err();
        assert!(missing.to_string().contains("rfdetr-nano"), "{missing}");
    }

    #[tokio::test]
    async fn api_error_includes_the_servers_message() {
        let app = Router::new().route(
            "/v1/detect",
            post(|| async {
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(serde_json::json!({"error":"queue is full"})),
                )
            }),
        );
        let error = client(&serve(app).await, None)
            .detect_jpeg(b"jpeg", "front")
            .await
            .unwrap_err();

        assert!(error.to_string().contains("queue is full"), "{error}");
    }

    #[tokio::test]
    async fn detection_and_comparison_send_their_own_query() {
        type Seen = Arc<Mutex<Vec<HashMap<String, String>>>>;
        async fn handler(
            State(seen): State<Seen>,
            headers: HeaderMap,
            Query(query): Query<HashMap<String, String>>,
            body: Bytes,
        ) -> Json<serde_json::Value> {
            assert_eq!(headers[header::CONTENT_TYPE], "image/jpeg");
            assert_eq!(&body[..], b"raw jpeg bytes");
            seen.lock().unwrap().push(query);
            Json(two_models())
        }

        let seen = Seen::default();
        let app = Router::new()
            .route("/v1/detect", post(handler))
            .with_state(Arc::clone(&seen));
        let url = serve(app).await;
        let configured = ImgidClient::new(
            &url,
            Some("rfdetr-small"),
            5,
            Some(0.3),
            7,
            vec!["person".to_string(), "car".to_string()],
        )
        .unwrap();
        configured
            .detect_jpeg(b"raw jpeg bytes", "front")
            .await
            .unwrap();
        let compared = configured
            .submit_for_comparison(b"raw jpeg bytes", "back")
            .await
            .unwrap();

        let requests = seen.lock().unwrap();
        let detect = &requests[0];
        assert_eq!(
            detect.get("models").map(String::as_str),
            Some("rfdetr-small")
        );
        assert_eq!(
            detect.get("classes").map(String::as_str),
            Some("person,car")
        );
        assert_eq!(detect.get("threshold").map(String::as_str), Some("0.3"));
        assert_eq!(detect.get("max_detections").map(String::as_str), Some("7"));
        assert_eq!(detect.get("source").map(String::as_str), Some("front"));

        let compare = &requests[1];
        assert_eq!(
            compare.get("classes").map(String::as_str),
            Some("person,car")
        );
        assert_eq!(compare.get("source").map(String::as_str), Some("back"));
        for absent in ["models", "threshold", "max_detections"] {
            assert!(
                !compare.contains_key(absent),
                "{absent} sent for comparison"
            );
        }
        assert_eq!(compared.len(), 2);
        assert_eq!(compared[1].model, "yolo26s");
        assert_eq!(compared[1].detections, 1);
        assert_eq!(compared[1].total_ms, Some(91.2));
    }
}
