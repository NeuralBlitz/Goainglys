package main
import (
 "regexp"
 "testing"
)
func TestRegistryIDsHave128BitsOfRandomMaterial(t *testing.T){
 pattern:=regexp.MustCompile(`^model_[0-9a-f]{32}$`)
 seen:=make(map[string]bool)
 for i:=0;i<200;i++{
  id:=generateID("model")
  if !pattern.MatchString(id) || seen[id]{t.Fatalf("invalid or repeated ID %q",id)}
  seen[id]=true
 }
}