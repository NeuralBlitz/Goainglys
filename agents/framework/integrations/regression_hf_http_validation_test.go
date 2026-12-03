package integrations

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestHFHTTPStatusAndResponseLimit(t *testing.T) {
	for _, status := range []int{200, 403} {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(status)
			_, _ = w.Write([]byte(strings.Repeat("x", 100*1024+1)))
		}))
		tool := &HuggingFaceTool{api: server.URL}
		_, err := tool.doRequest("GET", "/", nil)
		server.Close()
		if err == nil {
			t.Fatal("expected error", status)
		}
	}
}
