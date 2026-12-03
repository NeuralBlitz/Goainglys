package main

import (
	"math"
	"testing"
)

func TestNDCGShortJudgmentListDoesNotPanic(t *testing.T) {
	got:=CalculateNDCG([]string{"a","b","c","d"},[]int{1},4)
	if math.IsNaN(got)||math.IsInf(got,0)||math.Abs(got-1)>1e-12 {
		t.Fatalf("NDCG with one relevant judgment: %v",got)
	}
	if got:=CalculateNDCG([]string{"a"},[]int{3,2,1},5);got<0||got>1 {
		t.Fatalf("unbounded NDCG: %v",got)
	}
	if got:=CalculateNDCG([]string{"a"},nil,10);got!=0{
		t.Fatalf("empty labels: %v",got)
	}
}