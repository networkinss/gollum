package gollum

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"
)

// ModelContextLength asks an Ollama-compatible endpoint for the model's
// maximum context window in tokens (POST /api/show, model_info
// "<arch>.context_length"). It returns 0, nil when the endpoint answers but
// does not report the value, so a hosted endpoint without it is not an error.
// apiKey may be empty. A zero timeout means 30 seconds.
func ModelContextLength(ctx context.Context, endpoint, model, apiKey string, timeout time.Duration) (int, error) {
	if timeout <= 0 {
		timeout = 30 * time.Second
	}
	body, err := json.Marshal(map[string]string{"model": model})
	if err != nil {
		return 0, fmt.Errorf("ollama: failed to marshal request: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(endpoint, "/")+"/api/show", bytes.NewReader(body))
	if err != nil {
		return 0, fmt.Errorf("ollama: failed to create request: %w", err)
	}
	b := &ollamaBackend{apiKey: apiKey}
	b.setHeaders(req)

	resp, err := (&http.Client{Timeout: timeout}).Do(req)
	if err != nil {
		return 0, fmt.Errorf("ollama: request failed: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return 0, fmt.Errorf("ollama: /api/show returned status %d", resp.StatusCode)
	}
	var out struct {
		ModelInfo map[string]any `json:"model_info"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return 0, fmt.Errorf("ollama: failed to decode /api/show: %w", err)
	}
	if arch, ok := out.ModelInfo["general.architecture"].(string); ok {
		if n, ok := out.ModelInfo[arch+".context_length"].(float64); ok && n > 0 {
			return int(n), nil
		}
	}
	for k, v := range out.ModelInfo {
		if strings.HasSuffix(k, ".context_length") {
			if n, ok := v.(float64); ok && n > 0 {
				return int(n), nil
			}
		}
	}
	return 0, nil
}
