package tensor
import("math";"testing")
func TestBackwardSoftmaxFiniteDifference3D(t *testing.T){
 x:=New(2,3,2)
 grad:=New(2,3,2)
 for i:=range x.Data{x.Data[i]=float64(i%5)/7;grad.Data[i]=float64(i%4)-1}
 got:=BackwardSoftmax(x,grad,1)
 eps:=1e-6
 loss:=func()float64{v:=Softmax(x,1);sum:=0.0;for i,y:=range v.Data{sum+=y*grad.Data[i]};return sum}
 for i:=range x.Data{
  original:=x.Data[i]
  x.Data[i]=original+eps;plus:=loss()
  x.Data[i]=original-eps;minus:=loss()
  x.Data[i]=original
  expected:=(plus-minus)/(2*eps)
  if math.Abs(expected-got.Data[i])>1e-6{t.Fatalf("gradient %d got %g want %g",i,got.Data[i],expected)}
 }
}
func TestBackwardSoftmaxRejectsMismatchedShapes(t *testing.T){
 defer func(){if recover()==nil{t.Fatal("expected shape panic")}}()
 BackwardSoftmax(New(2,3),New(3,2),1)
}