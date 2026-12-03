package weakness_detector

import "testing"

func TestInvalidTrendWindow(t *testing.T) {
	d := NewDetector()
	for _, n := range []int{0, -1} {
		improving, trend := d.AnalyzePerformanceTrend(n)
		if improving || trend != 0 {
			t.Fatal(improving, trend)
		}
	}
}

func TestWeaknessOrdering(t *testing.T) {
	d := NewDetector()
	for i := 0; i < 3; i++ {
		d.RecordResult("task", "z", false, 1, 1, 0.5)
		d.RecordResult("task", "a", false, 1, 1, 0.5)
	}
	w, err := d.Detect(nil, "", 0)
	if err != nil || len(w) != 2 || w[0].TaskType != "a" {
		t.Fatal(w, err)
	}
}
