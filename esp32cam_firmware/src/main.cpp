#include "Arduino.h"
#include "esp_camera.h"
#include "WiFi.h"
#include "WebServer.h"
#include "img_converters.h"
#include "human_face_detect_msr01.hpp"
#include "human_face_detect_mnp01.hpp"
#include "face_recognition_112_v1_s8.hpp"
#include "quirc/quirc.h"

// AI Thinker ESP32-CAM pin map
#define CAM_PIN_PWDN    32
#define CAM_PIN_RESET   -1
#define CAM_PIN_XCLK     0
#define CAM_PIN_SIOD    26
#define CAM_PIN_SIOC    27
#define CAM_PIN_D7      35
#define CAM_PIN_D6      34
#define CAM_PIN_D5      39
#define CAM_PIN_D4      36
#define CAM_PIN_D3      21
#define CAM_PIN_D2      19
#define CAM_PIN_D1      18
#define CAM_PIN_D0       5
#define CAM_PIN_VSYNC   25
#define CAM_PIN_HREF    23
#define CAM_PIN_PCLK    22

#define WIFI_SSID "Airtel_Vairtel"
#define WIFI_PASS "pl4st1cm4n14"

WebServer server(80);

// Face pipeline — allocated after camera init to avoid brownout spike
HumanFaceDetectMSR01 *s1 = nullptr;
HumanFaceDetectMNP01 *s2 = nullptr;
FaceRecognition112V1S8 *recognizer = nullptr;

// ── Camera ────────────────────────────────────────────────────────────────────

bool initCamera() {
    camera_config_t cfg = {};
    cfg.ledc_channel  = LEDC_CHANNEL_0;
    cfg.ledc_timer    = LEDC_TIMER_0;
    cfg.pin_d0        = CAM_PIN_D0;
    cfg.pin_d1        = CAM_PIN_D1;
    cfg.pin_d2        = CAM_PIN_D2;
    cfg.pin_d3        = CAM_PIN_D3;
    cfg.pin_d4        = CAM_PIN_D4;
    cfg.pin_d5        = CAM_PIN_D5;
    cfg.pin_d6        = CAM_PIN_D6;
    cfg.pin_d7        = CAM_PIN_D7;
    cfg.pin_xclk      = CAM_PIN_XCLK;
    cfg.pin_pclk      = CAM_PIN_PCLK;
    cfg.pin_vsync     = CAM_PIN_VSYNC;
    cfg.pin_href      = CAM_PIN_HREF;
    cfg.pin_sccb_sda  = CAM_PIN_SIOD;
    cfg.pin_sccb_scl  = CAM_PIN_SIOC;
    cfg.pin_pwdn      = CAM_PIN_PWDN;
    cfg.pin_reset     = CAM_PIN_RESET;
    cfg.xclk_freq_hz  = 20000000;
    cfg.pixel_format  = PIXFORMAT_RGB565;   // needed by face pipeline
    cfg.frame_size    = FRAMESIZE_QVGA;     // 320×240
    cfg.jpeg_quality  = 12;
    cfg.fb_count      = psramFound() ? 2 : 1;
    cfg.fb_location   = psramFound() ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;

    esp_err_t err = esp_camera_init(&cfg);
    if (err == ESP_OK) {
        // Boost brightness and contrast for better face detection
        sensor_t *s = esp_camera_sensor_get();
        if (s) {
            s->set_brightness(s, 1);    // -2 to 2
            s->set_contrast(s, 1);      // -2 to 2
            s->set_saturation(s, 0);
            s->set_whitebal(s, 1);
            s->set_awb_gain(s, 1);
            s->set_exposure_ctrl(s, 1);
            s->set_aec2(s, 1);          // auto exposure
            s->set_gain_ctrl(s, 1);     // auto gain
        }
    }
    if (err != ESP_OK) {
        Serial.printf("Camera init FAILED: 0x%x\n", err);
        return false;
    }
    return true;
}

// ── Helper: detect face in frame, return keypoints of first face ──────────────

// Returns true and fills `landmarks` if a face was found.
bool detectFace(camera_fb_t *fb, std::vector<int> &landmarks) {
    std::vector<int> shape = {(int)fb->height, (int)fb->width, 3};
    auto stage1 = s1->infer((uint16_t *)fb->buf, shape);
    auto &results = s2->infer((uint16_t *)fb->buf, shape, stage1);
    if (results.empty()) return false;
    landmarks = results.front().keypoint;
    return true;
}

// ── Handlers ─────────────────────────────────────────────────────────────────

void handleCapture() {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
        server.send(500, "application/json", "{\"error\":\"capture_failed\"}");
        return;
    }
    uint8_t *jpg_buf = nullptr;
    size_t   jpg_len = 0;
    bool ok = fmt2jpg(fb->buf, fb->len, fb->width, fb->height,
                      PIXFORMAT_RGB565, 80, &jpg_buf, &jpg_len);
    esp_camera_fb_return(fb);
    if (!ok || !jpg_buf) {
        server.send(500, "application/json", "{\"error\":\"convert_failed\"}");
        return;
    }
    server.sendHeader("Content-Disposition", "inline; filename=capture.jpg");
    server.send_P(200, "image/jpeg", (const char *)jpg_buf, jpg_len);
    free(jpg_buf);
    Serial.printf("Capture served: %u bytes\n", (unsigned)jpg_len);
}

void handleEnroll() {
    String name = server.hasArg("name") ? server.arg("name") : "unknown";

    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
        server.send(500, "application/json", "{\"error\":\"capture_failed\"}");
        return;
    }

    std::vector<int> landmarks;
    if (!detectFace(fb, landmarks)) {
        esp_camera_fb_return(fb);
        server.send(400, "application/json", "{\"error\":\"no_face\"}");
        return;
    }

    std::vector<int> shape = {(int)fb->height, (int)fb->width, 3};
    int id = recognizer->enroll_id((uint16_t *)fb->buf, shape, landmarks,
                                   name.c_str(), /*update_flash=*/true);
    esp_camera_fb_return(fb);

    char buf[128];
    snprintf(buf, sizeof(buf), "{\"id\":%d,\"name\":\"%s\"}", id, name.c_str());
    server.send(200, "application/json", buf);
    Serial.printf("Enrolled id=%d name=%s\n", id, name.c_str());
}

void handleRecognize() {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
        server.send(500, "application/json", "{\"error\":\"capture_failed\"}");
        return;
    }

    std::vector<int> landmarks;
    if (!detectFace(fb, landmarks)) {
        esp_camera_fb_return(fb);
        server.send(400, "application/json", "{\"error\":\"no_face\"}");
        return;
    }

    std::vector<int> shape = {(int)fb->height, (int)fb->width, 3};
    face_info_t info = recognizer->recognize((uint16_t *)fb->buf, shape, landmarks);
    esp_camera_fb_return(fb);

    char buf[192];
    if (info.id < 0) {
        snprintf(buf, sizeof(buf), "{\"id\":-1,\"name\":\"\",\"similarity\":%.3f}", info.similarity);
    } else {
        snprintf(buf, sizeof(buf), "{\"id\":%d,\"name\":\"%s\",\"similarity\":%.3f}",
                 info.id, info.name.c_str(), info.similarity);
    }
    server.send(200, "application/json", buf);
    Serial.printf("Recognized id=%d name=%s sim=%.3f\n",
                  info.id, info.name.c_str(), info.similarity);
}

void handleEnrolled() {
    auto ids = recognizer->get_enrolled_ids();
    String json = "[";
    for (size_t i = 0; i < ids.size(); i++) {
        if (i > 0) json += ",";
        char entry[64];
        snprintf(entry, sizeof(entry), "{\"id\":%d,\"name\":\"%s\"}",
                 ids[i].id, ids[i].name.c_str());
        json += entry;
    }
    json += "]";
    server.send(200, "application/json", json);
}

void handleDeleteId() {
    if (!server.hasArg("id")) {
        server.send(400, "application/json", "{\"error\":\"missing id param\"}");
        return;
    }
    int id = server.arg("id").toInt();
    int remaining = recognizer->delete_id(id, /*update_flash=*/true);
    if (remaining < 0) {
        server.send(404, "application/json", "{\"error\":\"id not found\"}");
        return;
    }
    char buf[64];
    snprintf(buf, sizeof(buf), "{\"deleted\":%d,\"remaining\":%d}", id, remaining);
    server.send(200, "application/json", buf);
    Serial.printf("Deleted id=%d remaining=%d\n", id, remaining);
}

void handleStatus() {
    int enrolled = recognizer ? recognizer->get_enrolled_id_num() : -1;
    char buf[96];
    snprintf(buf, sizeof(buf),
             "{\"status\":\"ok\",\"camera\":\"OV2640\",\"enrolled\":%d}", enrolled);
    server.send(200, "application/json", buf);
}

void handleQR() {
    // Switch to QQVGA (160x120) to keep quirc's internal malloc small
    sensor_t *sen = esp_camera_sensor_get();
    if (sen) sen->set_framesize(sen, FRAMESIZE_QQVGA);
    delay(100);

    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
        if (sen) sen->set_framesize(sen, FRAMESIZE_QVGA);
        server.send(500, "application/json", "{\"error\":\"capture_failed\"}");
        return;
    }

    int w = fb->width, h = fb->height;
    uint8_t *gray = (uint8_t *)ps_malloc(w * h);
    if (!gray) {
        esp_camera_fb_return(fb);
        if (sen) sen->set_framesize(sen, FRAMESIZE_QVGA);
        server.send(500, "application/json", "{\"error\":\"out_of_memory\"}");
        return;
    }

    // Convert RGB565 → grayscale
    uint16_t *src = (uint16_t *)fb->buf;
    for (int i = 0; i < w * h; i++) {
        uint16_t p = src[i];
        uint8_t r = ((p >> 11) & 0x1F) << 3;
        uint8_t g = ((p >> 5)  & 0x3F) << 2;
        uint8_t b = (p & 0x1F) << 3;
        gray[i] = (r * 77 + g * 150 + b * 29) >> 8;
    }
    esp_camera_fb_return(fb);
    if (sen) sen->set_framesize(sen, FRAMESIZE_QVGA);  // restore

    struct quirc *qr = quirc_new();
    if (!qr) { free(gray); server.send(500, "application/json", "{\"error\":\"quirc_init_failed\"}"); return; }
    if (quirc_resize(qr, w, h) < 0) { quirc_destroy(qr); free(gray); server.send(500, "application/json", "{\"error\":\"quirc_resize_failed\"}"); return; }

    uint8_t *buf = quirc_begin(qr, nullptr, nullptr);
    memcpy(buf, gray, w * h);
    free(gray);
    quirc_end(qr);

    int count = quirc_count(qr);
    if (count == 0) { quirc_destroy(qr); server.send(404, "application/json", "{\"error\":\"no_qr_found\"}"); return; }

    struct quirc_code code;
    struct quirc_data data;
    quirc_extract(qr, 0, &code);
    quirc_decode_error_t err = quirc_decode(&code, &data);
    quirc_destroy(qr);

    if (err != QUIRC_SUCCESS) {
        char buf2[96];
        snprintf(buf2, sizeof(buf2), "{\"error\":\"decode_failed\",\"reason\":\"%s\"}", quirc_strerror(err));
        server.send(422, "application/json", buf2);
        return;
    }

    String json = "{\"data\":\"";
    for (int i = 0; i < data.payload_len; i++) {
        char c = (char)data.payload[i];
        if (c == '"') json += "\\\"";
        else if (c == '\\') json += "\\\\";
        else json += c;
    }
    json += "\",\"version\":";
    json += data.version;
    json += ",\"type\":";
    json += data.data_type;
    json += "}";

    server.send(200, "application/json", json);
    Serial.printf("QR decoded: %s\n", data.payload);
}

void handleRoot() {
    server.send(200, "text/html",
        "<!DOCTYPE html><html><body style='font-family:sans-serif;text-align:center;padding:30px'>"
        "<h2>ESP32-CAM Face API</h2>"
        "<img id='img' src='/capture' style='max-width:100%;border:1px solid #ccc'><br><br>"
        "<button onclick=\"document.getElementById('img').src='/capture?t='+Date.now()\" "
          "style='padding:10px 20px;font-size:15px;margin:4px'>Capture</button>"
        "<br><br>"
        "<input id='nm' placeholder='Name' style='padding:8px;font-size:15px'>"
        "<button onclick=\"fetch('/enroll?name='+document.getElementById('nm').value,{method:'POST'})"
          ".then(r=>r.json()).then(d=>alert(JSON.stringify(d)))\" "
          "style='padding:10px 20px;font-size:15px;margin:4px'>Enroll</button>"
        "<br><br>"
        "<button onclick=\"fetch('/recognize',{method:'POST'}).then(r=>r.json()).then(d=>alert(JSON.stringify(d)))\" "
          "style='padding:10px 20px;font-size:15px;margin:4px'>Recognize</button>"
        "<button onclick=\"fetch('/enrolled').then(r=>r.json()).then(d=>alert(JSON.stringify(d)))\" "
          "style='padding:10px 20px;font-size:15px;margin:4px'>List Enrolled</button>"
        "<br><br>"
        "<button onclick=\"fetch('/qr').then(r=>r.json()).then(d=>alert(JSON.stringify(d)))\" "
          "style='padding:10px 20px;font-size:15px;margin:4px'>Read QR</button>"
        "</body></html>"
    );
}

// ── Setup / Loop ──────────────────────────────────────────────────────────────

void setup() {
    Serial.begin(115200);
    delay(500);
    Serial.println("\nESP32-CAM Face API starting...");
    Serial.printf("PSRAM: %s (%u bytes free)\n",
                  psramFound() ? "found" : "NOT FOUND",
                  (unsigned)ESP.getFreePsram());

    if (!initCamera()) {
        Serial.println("Halted — camera init failed");
        return;
    }
    Serial.println("Camera OK");

    // Stagger face engine init to avoid simultaneous current spike
    delay(500);
    s1 = new HumanFaceDetectMSR01(0.1F, 0.3F, 10, 0.3F);  // lowered score thresh
    s2 = new HumanFaceDetectMNP01(0.2F, 0.3F, 10);          // lowered score thresh
    recognizer = new FaceRecognition112V1S8();
    int loaded = recognizer->set_ids_from_flash();
    Serial.printf("Face engine ready — %d IDs loaded from flash\n", loaded);

    IPAddress ip(192, 168, 1, 188);
    IPAddress gateway(192, 168, 1, 1);
    IPAddress subnet(255, 255, 255, 0);
    IPAddress dns(8, 8, 8, 8);
    WiFi.config(ip, gateway, subnet, dns);
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    Serial.printf("Connecting to %s", WIFI_SSID);
    while (WiFi.status() != WL_CONNECTED) {
        delay(500);
        Serial.print(".");
    }
    Serial.printf("\nConnected! URL: http://%s/\n", WiFi.localIP().toString().c_str());

    server.on("/",          HTTP_GET,    handleRoot);
    server.on("/capture",   HTTP_GET,    handleCapture);
    server.on("/status",    HTTP_GET,    handleStatus);
    server.on("/enrolled",  HTTP_GET,    handleEnrolled);
    server.on("/enroll",    HTTP_POST,   handleEnroll);
    server.on("/recognize", HTTP_POST,   handleRecognize);
    server.on("/enrolled",  HTTP_DELETE, handleDeleteId);
    server.on("/qr",        HTTP_GET,    handleQR);
    server.begin();
    Serial.println("HTTP server running");
}

void loop() {
    server.handleClient();
}
