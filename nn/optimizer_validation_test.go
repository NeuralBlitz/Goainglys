package nn
import ("math";"testing")
func TestOptimizerRejectsNonfiniteOrOutOfRangeHyperparameters(t *testing.T){
 invalid:=[]func(){
  func(){NewAdam(math.NaN(),.9,.999,1e-8)},
  func(){NewAdam(1,1,.999,1e-8)},
  func(){NewAdam(1,.9,.999,0)},
  func(){NewAdamW(1,.9,.999,1e-8,-1)},
  func(){NewSGD(0.1,1.1)},
  func(){NewRMSprop(0.1,1,1e-8,.9)},
  func(){NewLion(0.1,-.1,.99)},
 }
 for i,f:=range invalid{
  func(){defer func(){if recover()==nil{t.Errorf("invalid config %d accepted",i)}}();f()}()
 }
}
func TestOptimizerValidHyperparameters(t *testing.T){
 NewAdam(1e-3,.9,.999,1e-8)
 NewAdamW(1e-3,.9,.999,1e-8,.01)
 NewSGD(.1,.9)
 NewRMSprop(.1,.9,1e-8,.9)
 NewLion(.1,.9,.99)
}