package main
import ("net/http";"net/http/httptest";"testing")
func TestRegistryDoesNotServeSourceOrArtifacts(t *testing.T){
 router:=newRegistryMux(NewAPIServer(NewModelRegistry(t.TempDir())))
 for _,path:=range []string{"/go.mod","/main.go","/data/artifacts/test.bin","/../go.mod"}{
  req:=httptest.NewRequest(http.MethodGet,path,nil)
  w:=httptest.NewRecorder();router.ServeHTTP(w,req)
  if w.Code!=http.StatusNotFound{t.Fatalf("path %q got %d",path,w.Code)}
 }
}
func TestRegistryAPIStillAvailable(t *testing.T){
 router:=newRegistryMux(NewAPIServer(NewModelRegistry(t.TempDir())))
 w:=httptest.NewRecorder();router.ServeHTTP(w,httptest.NewRequest(http.MethodGet,"/api/summary",nil))
 if w.Code!=http.StatusOK{t.Fatalf("API status %d",w.Code)}
}