//! Streams text and provisional tool progress through the existing LLM client.
//! Running this example makes one generation request only when URL and prompt are supplied.
//! With `WAVESPEED_API_KEY` set, try `cargo run --example llm_streaming -- wavespeed:///deepseek/deepseek-v4-flash "What is the weather in Pune?"`.

use futures_util::StreamExt;
use modelcogs::ModelError;
use modelcogs::llm::{
    LlmEvent, LlmOptions, LlmOutput, LlmResponse, Message, MessagePart, Role, ToolDefinition,
};
use serde_json::json;

/// Accepts an explicit model URL and prompt; without them, prints usage without generating.
#[tokio::main]
async fn main() -> Result<(), ModelError> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (route, options, message) = match args.as_slice() {
        [route, prompt] => (
            route,
            LlmOptions::default().with_tools(vec![ToolDefinition::new(
                "get_weather",
                "Get the weather for a city",
                json!({"type":"object", "properties":{"city":{"type":"string"}}, "required":["city"]}),
            )]),
            Message::user(prompt),
        ),
        [route, prompt, before_png_url, after_png_url] => (
            route,
            LlmOptions::default(),
            Message::from_parts(Role::User, [
                MessagePart::text("Approved design:"),
                MessagePart::url("image/png", before_png_url),
                MessagePart::text("Current build:"),
                MessagePart::url("image/png", after_png_url),
                MessagePart::text(prompt),
            ]),
        ),
        _ => {
            println!("Usage: cargo run --example llm_streaming -- <model-url> <prompt> [<before-png-url> <after-png-url>]");
            return Ok(());
        }
    };
    let client = options.create(route).await?;
    let mut events = client.stream(&[message]).await?;
    while let Some(event) = events.next().await {
        match event? {
            LlmEvent::TextDelta { text } => print!("{text}"),
            LlmEvent::ToolCallDelta {
                index,
                id,
                name_delta,
                arguments_delta,
            } => {
                println!(
                    "\nTool progress {index} ({id:?}): name={name_delta:?}, args={arguments_delta}"
                );
            }
            LlmEvent::Completed { response } => show_completed(response),
            _ => {}
        }
    }
    Ok(())
}

/// Shows validated final results; the application decides whether and how to execute tools.
fn show_completed(response: LlmResponse) {
    println!("\nCompleted; reported usage: {:?}", response.usage);
    match response.output {
        LlmOutput::Text(value) => println!("Final text: {value}"),
        LlmOutput::Json(value) => println!("Final JSON: {value}"),
        LlmOutput::ToolCalls { calls, .. } => {
            for call in calls {
                println!(
                    "Requested tool: {} ({}) with {}",
                    call.name, call.id, call.args
                );
            }
        }
    }
}
