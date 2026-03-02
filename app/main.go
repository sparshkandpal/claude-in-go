package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"bytes"
	"path/filepath"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
)

type ReadArgs struct {
	FilePath string `json:"file_path"`
}

type WriteArgs struct {
	FilePath string `json:"file_path"`
	Content  string `json:"content"`
}

type BashArgs struct {
	Command string `json:"command"`
}



func main() {
	var prompt string
	flag.StringVar(&prompt, "p", "", "Prompt to send to LLM")
	flag.Parse()

	if prompt == "" {
		panic("Prompt must not be empty")
	}

	apiKey := os.Getenv("OPENROUTER_API_KEY")
	baseUrl := os.Getenv("OPENROUTER_BASE_URL")
	if baseUrl == "" {
		baseUrl = "https://openrouter.ai/api/v1"
	}

	if apiKey == "" {
		panic("Env variable OPENROUTER_API_KEY not found")
	}

	tools := []openai.ChatCompletionToolUnionParam{
		openai.ChatCompletionFunctionTool(
			openai.FunctionDefinitionParam{
				Name:        "Read",
				Description: openai.String("Read and return the contents of a file"),
				Parameters: openai.FunctionParameters{
					"type": "object",
					"properties": map[string]any{
						"file_path": map[string]any{
							"type":        "string",
							"description": "The path to the file to read",
						},
					},
					"required": []string{"file_path"},
				},
			},
		),
		openai.ChatCompletionFunctionTool(
			openai.FunctionDefinitionParam{
				Name:        "Write",
				Description: openai.String("Write content to a file"),
				Parameters: openai.FunctionParameters{
					"type": "object",
					"required": []string{"file_path", "content"},
					"properties": map[string]any{
						"file_path": map[string]any{
							"type":        "string",
							"description": "The path to the file to write to",
						},
						"content": map[string]any{
							"type":        "string",
							"description": "The content to write to the file",
						},
					},
				},
			},
		),
		openai.ChatCompletionFunctionTool(
			openai.FunctionDefinitionParam{
				Name:        "Bash",
				Description: openai.String("Execute a Bash command"),
				Parameters: openai.FunctionParameters{
					"type": "object",
					"properties": map[string]any{
						"command": map[string]any{
							"type":        "string",
							"description": "The command to execute",
						},
					},
					"required": []string{"command"},
				},
			},
		),
	}

	messages := []openai.ChatCompletionMessageParamUnion{
		openai.UserMessage(prompt),
	}

	for {
		resp, err := callLLMModel(apiKey, baseUrl, messages, tools)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}

		if len(resp.Choices) == 0 {
			panic("No choices in response")
		}

		msg := resp.Choices[0].Message
		messages = append(messages, msg.ToParam())

		if len(msg.ToolCalls) == 0 {
			fmt.Print(msg.Content)
			return
		}

		for _, toolCall := range msg.ToolCalls {
			var result string
			if toolCall.Function.Name == "Read" {
				var args ReadArgs
				if err := json.Unmarshal([]byte(toolCall.Function.Arguments), &args); err != nil {
					fmt.Fprintf(os.Stderr, "failed to parse tool arguments: %v\n", err)
					os.Exit(1)
				}
				cleanPath := filepath.Clean(args.FilePath)
				data, err := os.ReadFile(cleanPath)
				if err != nil {
					fmt.Fprintf(os.Stderr, "failed to read file: %v\n", err)
					os.Exit(1)
				}
				result = string(data)
			} else if toolCall.Function.Name == "Write" {
				var args WriteArgs
				if err := json.Unmarshal([]byte(toolCall.Function.Arguments), &args); err != nil {
					fmt.Fprintf(os.Stderr, "failed to parse tool arguments: %v\n", err)
					os.Exit(1)
				}
				cleanPath := filepath.Clean(args.FilePath)
				if err := os.WriteFile(cleanPath, []byte(args.Content), 0644); err != nil {
					fmt.Fprintf(os.Stderr, "failed to write file: %v\n", err)
					os.Exit(1)
				}
				result = args.Content
			} else if toolCall.Function.Name == "Bash" {
				var args BashArgs
				if err := json.Unmarshal([]byte(toolCall.Function.Arguments), &args); err != nil {
					fmt.Fprintf(os.Stderr, "failed to parse tool arguments: %v\n", err)
					os.Exit(1)
				}

				cmd := exec.Command("bash", "-c", args.Command)
				var out bytes.Buffer
				cmd.Stdout = &out
				cmd.Stderr = &out
				if err := cmd.Run(); err != nil {
					fmt.Fprintf(os.Stderr, "failed to execute command: %v\n", err)
					os.Exit(1)
				}
				result = out.String()
			}
			messages = append(messages, openai.ToolMessage(result, toolCall.ID))
		}
	}
}

func callLLMModel(apiKey, baseUrl string, messages []openai.ChatCompletionMessageParamUnion, tools []openai.ChatCompletionToolUnionParam) (openai.ChatCompletion, error) {
	client := openai.NewClient(option.WithAPIKey(apiKey), option.WithBaseURL(baseUrl))
	resp, err	:= client.Chat.Completions.New(context.Background(),
		openai.ChatCompletionNewParams{
			Model:    "anthropic/claude-haiku-4.5",
			Messages: messages,
			Tools:    tools,
		},
	)
	if err != nil {
		return openai.ChatCompletion{}, err
	}
	return *resp, nil
}
