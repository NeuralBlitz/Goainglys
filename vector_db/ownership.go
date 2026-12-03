package main

import (
	"fmt"
	"math"
	"reflect"
)

// cloneVector validates and owns the vector slice. Callers must not mutate an
// input slice concurrently with the call that receives it.
func cloneVector(vector []float64, dimension int) ([]float64, error) {
	if len(vector) != dimension {
		return nil, fmt.Errorf("vector dimension mismatch: expected %d, got %d", dimension, len(vector))
	}
	for _, value := range vector {
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return nil, fmt.Errorf("vector contains nonfinite component")
		}
	}
	return append([]float64(nil), vector...), nil
}

// cloneMetadata recursively copies maps with string keys, slices, arrays and
// scalar values. Pointers, channels, functions, structs and cyclic containers
// are not supported: they cannot be safely owned as arbitrary metadata.
// The depth bound makes cycles fail rather than recurse indefinitely.
func cloneMetadata(metadata map[string]interface{}) (map[string]interface{}, error) {
	if metadata == nil {
		return nil, nil
	}
	copied, err := cloneMetadataValue(reflect.ValueOf(metadata), 0)
	if err != nil {
		return nil, err
	}
	return copied.Interface().(map[string]interface{}), nil
}

const maxMetadataDepth = 64

func cloneMetadataValue(value reflect.Value, depth int) (reflect.Value, error) {
	if depth > maxMetadataDepth {
		return reflect.Value{}, fmt.Errorf("metadata nesting exceeds %d", maxMetadataDepth)
	}
	switch value.Kind() {
	case reflect.Interface:
		if value.IsNil() {
			return reflect.Zero(value.Type()), nil
		}
		inside, err := cloneMetadataValue(value.Elem(), depth+1)
		if err != nil {
			return reflect.Value{}, err
		}
		out := reflect.New(value.Type()).Elem()
		out.Set(inside)
		return out, nil
	case reflect.Map:
		if value.IsNil() {
			return reflect.Zero(value.Type()), nil
		}
		if value.Type().Key().Kind() != reflect.String {
			return reflect.Value{}, fmt.Errorf("metadata map must use string keys: %s", value.Type())
		}
		out := reflect.MakeMapWithSize(value.Type(), value.Len())
		iter := value.MapRange()
		for iter.Next() {
			child, err := cloneMetadataValue(iter.Value(), depth+1)
			if err != nil {
				return reflect.Value{}, err
			}
			out.SetMapIndex(iter.Key(), child)
		}
		return out, nil
	case reflect.Slice:
		if value.IsNil() {
			return reflect.Zero(value.Type()), nil
		}
		out := reflect.MakeSlice(value.Type(), value.Len(), value.Len())
		for i := 0; i < value.Len(); i++ {
			child, err := cloneMetadataValue(value.Index(i), depth+1)
			if err != nil {
				return reflect.Value{}, err
			}
			out.Index(i).Set(child)
		}
		return out, nil
	case reflect.Array:
		out := reflect.New(value.Type()).Elem()
		for i := 0; i < value.Len(); i++ {
			child, err := cloneMetadataValue(value.Index(i), depth+1)
			if err != nil {
				return reflect.Value{}, err
			}
			out.Index(i).Set(child)
		}
		return out, nil
	case reflect.Bool, reflect.String,
		reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64,
		reflect.Float32, reflect.Float64:
		return value, nil
	default:
		return reflect.Value{}, fmt.Errorf("unsupported metadata type %s", value.Type())
	}
}

// cloneItem prevents search callers from mutating index-owned vectors and maps.
// The database read lock must be held while reading the referenced state.
func cloneItem(item VectorItem, metadata map[string]interface{}) (VectorItem, error) {
	copiedMeta, err := cloneMetadata(metadata)
	if err != nil {
		return VectorItem{}, err
	}
	item.Vector = append([]float64(nil), item.Vector...)
	item.Metadata = copiedMeta
	return item, nil
}
