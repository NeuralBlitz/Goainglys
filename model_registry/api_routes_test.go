package main
import(
 "net/http"
 "net/http/httptest"
 "strings"
 "testing"
)
func TestNestedRegistryRoutesReachTheirHandlers(t *testing.T){
 store:=NewModelRegistry(t.TempDir())
 model,err:=store.CreateModel("demo","","go",nil)
 if err!=nil {t.Fatal(err)}
 version,err:=store.RegisterVersion(model.ID,"v1","","","","",[]byte("artifact"),nil,nil)
 if err!=nil{t.Fatal(err)}
 server:=NewAPIServer(store)
 for _,tc:=range []struct{path,contains string}{
  {"/api/models/"+model.ID+"/versions",version.ID},
  {"/api/models/"+model.ID+"/versions/"+version.ID,version.ID},
  {"/api/models/"+model.ID+"/artifact/"+version.ID,"artifact"},
 }{
  req:=httptest.NewRequest(http.MethodGet,tc.path,nil)
  w:=httptest.NewRecorder();server.ServeHTTP(w,req)
  if w.Code!=http.StatusOK || !strings.Contains(w.Body.String(),tc.contains){
   t.Fatalf("route %s code %d body=%q",tc.path,w.Code,w.Body.String())
  }
 }
}
func TestNestedRoutesRejectAmbiguousSuffixes(t *testing.T){
 server:=NewAPIServer(NewModelRegistry(t.TempDir()))
 for _,path:=range []string{"/api/models/a/versions/x/extra","/api/models/a//versions","/api/models/"}{
  w:=httptest.NewRecorder();server.ServeHTTP(w,httptest.NewRequest(http.MethodGet,path,nil))
  if w.Code!=http.StatusNotFound{t.Fatalf("path %s got %d",path,w.Code)}
 }
}