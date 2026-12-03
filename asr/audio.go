package asr

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
)

// Audio represents loaded audio data
type Audio struct {
	SampleRate int
	Channels   int
	Samples    []float64
	Duration   float64
}

// LoadWAV loads a WAV file from disk
// LoadWAV decodes RIFF PCM WAV files into mono floating-point samples.
// Multi-channel inputs are averaged per frame. Only 8-bit unsigned and
// 16-bit signed little-endian PCM are supported.
func LoadWAV(filename string) (*Audio, error) {
	f, err := os.Open(filename)
	if err != nil { return nil, err }
	defer f.Close()
	info, err := f.Stat()
	if err != nil { return nil, err }
	const maxWAVBytes int64 = 256 << 20
	if info.Size() > maxWAVBytes { return nil, fmt.Errorf("WAV exceeds %d bytes",maxWAVBytes) }
	var header [12]byte
	if _, err := io.ReadFull(f, header[:]); err != nil { return nil, fmt.Errorf("truncated RIFF header: %w",err) }
	if string(header[:4]) != "RIFF" || string(header[8:12]) != "WAVE" {
		return nil, fmt.Errorf("not a RIFF/WAVE file")
	}
	var sampleRate, channels, bits, blockAlign int
	foundFormat := false
	for {
		var chunk [8]byte
		_, err := io.ReadFull(f,chunk[:])
		if err == io.EOF { break }
		if err != nil { return nil, fmt.Errorf("truncated WAV chunk header: %w",err) }
		size := int64(binary.LittleEndian.Uint32(chunk[4:]))
		if size > maxWAVBytes || size > info.Size() {
			return nil, fmt.Errorf("invalid WAV chunk length")
		}
		switch string(chunk[:4]) {
		case "fmt ":
			if size < 16 { return nil, fmt.Errorf("invalid WAV fmt chunk") }
			var format [16]byte
			if _, err := io.ReadFull(f,format[:]);err!=nil{return nil,fmt.Errorf("truncated WAV fmt: %w",err)}
			if binary.LittleEndian.Uint16(format[:2])!=1{return nil,fmt.Errorf("only PCM WAV supported")}
			channels=int(binary.LittleEndian.Uint16(format[2:4]))
			sampleRate=int(binary.LittleEndian.Uint32(format[4:8]))
			blockAlign=int(binary.LittleEndian.Uint16(format[12:14]))
			bits=int(binary.LittleEndian.Uint16(format[14:16]))
			if channels<1||channels>8||sampleRate<=0||(bits!=8&&bits!=16)||blockAlign!=channels*(bits/8){
				return nil,fmt.Errorf("unsupported WAV channel/sample layout")
			}
			if _,err:=io.CopyN(io.Discard,f,size-16);err!=nil{return nil,fmt.Errorf("truncated WAV fmt extension: %w",err)}
			foundFormat=true
		case "data":
			if !foundFormat{return nil,fmt.Errorf("WAV fmt chunk must precede audio data")}
			if size%int64(blockAlign)!=0{return nil,fmt.Errorf("incomplete WAV sample frame")}
			frameCount:=int(size/int64(blockAlign))
			raw:=make([]byte,int(size))
			if _,err:=io.ReadFull(f,raw);err!=nil{return nil,fmt.Errorf("truncated WAV samples: %w",err)}
			samples:=make([]float64,frameCount)
			stride:=bits/8
			for frame:=0;frame<frameCount;frame++{
				sum:=0.0
				for channel:=0;channel<channels;channel++{
					offset:=frame*blockAlign+channel*stride
					if bits==16{
						value:=int16(binary.LittleEndian.Uint16(raw[offset:offset+2]))
						sum+=float64(value)/32768
					}else{
						sum+=(float64(raw[offset])-128)/128
					}
				}
				samples[frame]=sum/float64(channels)
			}
			return &Audio{
				SampleRate:sampleRate,Channels:1,Samples:samples,
				Duration:float64(frameCount)/float64(sampleRate),
			},nil
		default:
			if _,err:=io.CopyN(io.Discard,f,size);err!=nil{return nil,fmt.Errorf("truncated WAV chunk: %w",err)}
		}
		if size%2==1{
			if _,err:=io.CopyN(io.Discard,f,1);err!=nil{return nil,fmt.Errorf("truncated WAV chunk padding: %w",err)}
		}
	}
	return nil,fmt.Errorf("WAV contains no supported PCM data chunk")
}
// SaveWAV saves audio to a WAV file
func (a *Audio) SaveWAV(filename string) error {
	f, err := os.Create(filename)
	if err != nil {
		return err
	}
	defer f.Close()

	// Write RIFF header

	if _, err := f.Write([]byte("RIFF")); err != nil { return err }
	fileSize := 36 + len(a.Samples)*2
	if err := binary.Write(f, binary.LittleEndian, int32(fileSize)); err != nil { return err }

	if _, err := f.Write([]byte("WAVE")); err != nil { return err }

	// Write fmt chunk

	if _, err := f.Write([]byte("fmt ")); err != nil { return err }
	if err := binary.Write(f, binary.LittleEndian, int32(16)); err != nil { return err } // fmt chunk size
	if err := binary.Write(f, binary.LittleEndian, int16(1)); err != nil { return err }  // PCM format
	if err := binary.Write(f, binary.LittleEndian, int16(a.Channels)); err != nil { return err }
	if err := binary.Write(f, binary.LittleEndian, int32(a.SampleRate)); err != nil { return err }
	byteRate := a.SampleRate * a.Channels * 2
	if err := binary.Write(f, binary.LittleEndian, int32(byteRate)); err != nil { return err }
	blockAlign := int16(a.Channels * 2)
	if err := binary.Write(f, binary.LittleEndian, blockAlign); err != nil { return err }
	if err := binary.Write(f, binary.LittleEndian, int16(16)); err != nil { return err } // 16-bit

	// Write data chunk

	if _, err := f.Write([]byte("data")); err != nil { return err }
	if err := binary.Write(f, binary.LittleEndian, int32(len(a.Samples)*2)); err != nil { return err }

	// Write samples
	for _, sample := range a.Samples {
		sampleInt := int16(math.Max(-1, math.Min(1, sample)) * 32767)
		if err := binary.Write(f, binary.LittleEndian, sampleInt); err != nil { return err }
	}

	return f.Close()
}

// Resample resamples the audio to a new sample rate
func (a *Audio) Resample(targetRate int) *Audio {
	if a.SampleRate <= 0 || targetRate <= 0 {
		panic("sample rates must be positive")
	}
	if a.SampleRate == targetRate {
		return &Audio{
			SampleRate: a.SampleRate,
			Channels: a.Channels,
			Samples: append([]float64(nil), a.Samples...),
			Duration: a.Duration,
		}
	}
	if len(a.Samples) == 0 {
		return &Audio{SampleRate: targetRate, Channels: a.Channels, Duration: a.Duration}
	}
	ratio := float64(targetRate) / float64(a.SampleRate)
	newCount := float64(len(a.Samples)) * ratio
	if math.IsInf(newCount, 0) || newCount > float64(int(^uint(0)>>1)) {
		panic("resampled audio is too large")
	}
	newLen := int(newCount)
	if newLen < 1 {
		newLen = 1
	}
	newSamples := make([]float64, newLen)
	for i := 0; i < newLen; i++ {
		pos := float64(i) / ratio
		idx := int(pos)
		if idx >= len(a.Samples)-1 {
			newSamples[i] = a.Samples[len(a.Samples)-1]
		} else {
			frac := pos - float64(idx)
			newSamples[i] = a.Samples[idx]*(1-frac) + a.Samples[idx+1]*frac
		}
	}
	return &Audio{
		SampleRate: targetRate,
		Channels: a.Channels,
		Samples: newSamples,
		Duration: a.Duration,
	}
}
// Normalize normalizes audio to [-1, 1] range
func (a *Audio) Normalize() {
	maxVal := 0.0
	for _, s := range a.Samples {
		if math.Abs(s) > maxVal {
			maxVal = math.Abs(s)
		}
	}

	if maxVal > 0 {
		for i := range a.Samples {
			a.Samples[i] /= maxVal
		}
	}
}

// PreEmphasis applies pre-emphasis filter to boost high frequencies
func (a *Audio) PreEmphasis(coef float64) {
	if math.IsNaN(coef) || math.IsInf(coef, 0) {
		panic("pre-emphasis coefficient must be finite")
	}
	if len(a.Samples) == 0 {
		return
	}
	for i := len(a.Samples) - 1; i > 0; i-- {
		a.Samples[i] = a.Samples[i] - coef*a.Samples[i-1]
	}
	a.Samples[0] *= (1 - coef)
}
