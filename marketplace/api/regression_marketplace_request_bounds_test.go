package api

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"marketplace/apps"
)

func TestMarketplaceRejectsOversizedBody(t *testing.T) {
	h := NewMarketplaceAPI(apps.NewAppRegistry()).Handler()
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/api/apps", strings.NewReader(strings.Repeat("x", (1<<20)+1))))
	if w.Code != http.StatusRequestEntityTooLarge {
		t.Fatal(w.Code)
	}
}

func TestCreatedJSONHeaders(t *testing.T) {
	w := httptest.NewRecorder()
	sendJSONStatus(w, http.StatusCreated, map[string]string{"id": "a"})
	if w.Code != 201 || w.Result().Header.Get("Content-Type") != "application/json" {
		t.Fatal(w.Code, w.Result().Header)
	}
}
