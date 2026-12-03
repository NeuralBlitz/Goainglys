package main
import "testing"
func TestHNSWSearchBackfillsDisconnectedComponents(t *testing.T){
 index:=NewHNSWIndex(2,EuclideanDistance)
 index.Add("a",[]float64{0,0})
 index.Add("b",[]float64{1,0})
 index.Add("c",[]float64{2,0})
 index.lock.Lock()
 for _,node:=range index.nodes{node.Neighbors=map[int][]*HNSWNode{}}
 index.lock.Unlock()
 found,err:=index.Search([]float64{0,0},3,EuclideanDistance)
 if err!=nil{t.Fatal(err)}
 if len(found)!=3{t.Fatalf("disconnected search returned %d of 3: %#v",len(found),found)}
 seen:=map[string]bool{}
 for _,v:=range found{if seen[v.ID]{t.Fatalf("duplicate ID %q",v.ID)};seen[v.ID]=true}
}
func TestHNSWSearchTieBreaksByID(t *testing.T){
 index:=NewHNSWIndex(2,EuclideanDistance)
 index.Add("b",[]float64{0,0})
 index.Add("a",[]float64{0,0})
 results,err:=index.Search([]float64{0,0},2,EuclideanDistance)
 if err!=nil || len(results)!=2||results[0].ID!="a"{t.Fatalf("ties should be ID-ordered: %v %v",results,err)}
}