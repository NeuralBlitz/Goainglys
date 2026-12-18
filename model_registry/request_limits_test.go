package main
import (
 "net/http"
 "net/http/httptest"
 "strings"
 "testing"
)
func TestRegistryRejectsOversizedJSONUpload(t *testing.T){
 s:=NewAPIServer(NewModelRegistry(t.TempDir()))
 req:=httptest.NewRequest(http.MethodPost,"/api/models",strings.NewReader(strings.Repeat("x",1024)))
 req.ContentLength=maxRegistryRequestBytes+1
 w:=httptest.NewRecorder();s.ServeHTTP(w,req)
 if w.Code!=http.StatusRequestEntityTooLarge{t.Fatalf("status=%d",w.Code)}
}
func TestRegistryDoesNotRegisterInvalidBinaryAsVersion(t *testing.T){
 store:=NewModelRegistry(t.TempDir())
 m,err:=store.CreateModel("a","","go",nil);if err!=nil{t.Fatal(err)}
 s:=NewAPIServer(store)
 req:=httptest.NewRequest(http.MethodPost,"/api/models/"+m.ID+"/versions",strings.NewReader("binary-data"))
 req.Header.Set("Content-Type","application/octet-stream")
 w:=httptest.NewRecorder();s.ServeHTTP(w,req)
 if w.Code!=http.StatusUnsupportedMediaType{t.Fatalf("status=%d",w.Code)}
 if len(store.ListVersions(m.ID))!=0{t.Fatal("invalid upload created a version")}
}