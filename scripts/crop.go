package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"image"
	"image/jpeg"
	"io"
	"mime/multipart"
	"net/http"
	"os"
	"path/filepath"

	"github.com/disintegration/imaging"
	"github.com/nfnt/resize"
)

const (
	detectionURL = "http://isturtle.iadlab.ru/img_object_detection_to_json"
	dirPath      = "../photos" // Path to the directory containing images
	resultPath   = "../heads"  // Path to the directory containing images
)

// DetectionResponse represents the JSON structure of the detection API response
type DetectionResponse struct {
	DetectObjects []DetectObjects `json:"detect_objects"`
}

type DetectObjects struct {
	Name       string  `json:"name"`
	Confidence float64 `json:"confidence"`
	Xmin       float64 `json:"xmin"`
	Xmax       float64 `json:"xmax"`
	Ymin       float64 `json:"ymin"`
	Ymax       float64 `json:"ymax"`
}

func main() {
	// Read all files in the directory
	files, err := os.ReadDir(dirPath)
	if err != nil {
		fmt.Println("Error reading directory:", err)
		return
	}

	for _, file := range files {
		if file.IsDir() {
			continue
		}

		if filepath.Ext(file.Name()) != ".jpg" {
			continue
		}

		filePath := filepath.Join(dirPath, file.Name())
		detected, err := detectTurtles(filePath)
		if err != nil {
			fmt.Printf("Error processing file %s: %v\n", file.Name(), err)
			continue
		}

		// Process each detected turtle and save it with a unique ID
		for i, obj := range detected.DetectObjects {
			err = cropAndSaveTurtle(filePath, obj, i)
			if err != nil {
				fmt.Printf("Error saving turtle for file %s: %v\n", file.Name(), err)
			}

			fmt.Printf("Processed file %s with ID %d: Name=%s, Confidence=%f, Xmin=%f, Xmax=%f, Ymin=%f, Ymax=%f\n", file.Name(), i, obj.Name, obj.Confidence, obj.Xmin, obj.Xmax, obj.Ymin, obj.Ymax)
		}
	}
}

// detectTurtles sends the image to the detection service and parses the response
func detectTurtles(filePath string) (*DetectionResponse, error) {
	file, err := os.Open(filePath)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	// Prepare multipart form data with the image file
	var b bytes.Buffer
	writer := multipart.NewWriter(&b)
	part, err := writer.CreateFormFile("file", filepath.Base(filePath))
	if err != nil {
		return nil, err
	}
	_, err = io.Copy(part, file)
	if err != nil {
		return nil, err
	}
	writer.Close()

	// Create a POST request to the detection endpoint
	req, err := http.NewRequest("POST", detectionURL, &b)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", writer.FormDataContentType())

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("unsuccessful HTTP status: %s", resp.Status)
	}

	// Parse the JSON response
	var detectionResp DetectionResponse
	err = json.NewDecoder(resp.Body).Decode(&detectionResp)
	return &detectionResp, err
}

// cropAndSaveTurtle extracts and saves each detected turtle in a new file
func cropAndSaveTurtle(filePath string, obj DetectObjects, id int) error {
	file, err := os.Open(filePath)
	if err != nil {
		return err
	}
	defer file.Close()

	// Decode the original image
	img, _, err := image.Decode(file)
	if err != nil {
		return err
	}

	xmin, ymin := int(obj.Xmin), int(obj.Ymin)
	xmax, ymax := int(obj.Xmax), int(obj.Ymax)

	// Define the bounding box coordinates for the detected turtle
	croppedImg := imaging.Crop(img, image.Rect(xmin, ymin, xmax, ymax))

	// Generate a new file name with an ID suffix
	newFileName := fmt.Sprintf("%s_%d.jpg", filePath, id)
	newFile, err := os.Create(newFileName)
	if err != nil {
		return err
	}
	defer newFile.Close()

	// Save the cropped image
	return jpeg.Encode(newFile, resize.Resize(0, 0, croppedImg, resize.Lanczos3), nil)
}
