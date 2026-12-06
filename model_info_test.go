package gollum

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
)

func showServer(t *testing.T, status int, body string, auth *string) *httptest.Server {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/show" || r.Method != http.MethodPost {
			t.Errorf("unexpected %s %s", r.Method, r.URL.Path)
		}
		if auth != nil {
			*auth = r.Header.Get("Authorization")
		}
		w.WriteHeader(status)
		w.Write([]byte(body))
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestModelContextLengthFound(t *testing.T) {
	var auth string
	srv := showServer(t, 200, `{"model_info":{"general.architecture":"gemma3","gemma3.context_length":131072,"llama.context_length":1}}`, &auth)
	n, err := ModelContextLength(context.Background(), srv.URL, "gemma3", "k", 0)
	if err != nil || n != 131072 {
		t.Fatalf("got %d, %v; want 131072", n, err)
	}
	if auth != "Bearer k" {
		t.Errorf("Authorization = %q", auth)
	}
}

func TestModelContextLengthSuffixFallback(t *testing.T) {
	srv := showServer(t, 200, `{"model_info":{"foo.context_length":8192}}`, nil)
	if n, err := ModelContextLength(context.Background(), srv.URL, "m", "", 0); err != nil || n != 8192 {
		t.Fatalf("got %d, %v", n, err)
	}
}

func TestModelContextLengthMissingIsZeroNoError(t *testing.T) {
	srv := showServer(t, 200, `{"model_info":{}}`, nil)
	if n, err := ModelContextLength(context.Background(), srv.URL, "m", "", 0); err != nil || n != 0 {
		t.Fatalf("got %d, %v; want 0, nil", n, err)
	}
}

func TestModelContextLengthNotFoundIsError(t *testing.T) {
	srv := showServer(t, 404, `{"error":"model not found"}`, nil)
	if _, err := ModelContextLength(context.Background(), srv.URL, "m", "", 0); err == nil {
		t.Fatal("want error on 404")
	}
}
