import "dotenv/config";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import {
  createAgent,
  createMiddleware,
  llmToolSelectorMiddleware,
  modelFallbackMiddleware,
  piiRedactionMiddleware,
  summarizationMiddleware,
  tool,
} from "langchain";
import { MemorySaver } from "@langchain/langgraph";
import z from "zod";

// Simple Regex patterns (Extend these as needed)
const PII_PATTERNS = {
  EMAIL: /[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}/g,
  PHONE: /(\+\d{1,2}\s?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}/g,
  // Add Credit Card, SSN, etc. here
  CREDIT_CARD: /\b(?:\d[ -]*?){13,16}\b/g,
  SSN: /\b\d{3}-\d{2}-\d{4}\b/g,
};

const systemPrompt = `You are a helpful and humourous assistant. If the user asks for weather and does not provide a city, you MUST use the 'GetUserLocation' tool to find their location first.`;

const sendEmail = tool(
  (input) => {
    return `Email sent to ${input.recipient} with subject: ${input.subject}`;
  },
  {
    name: "SendEmail",
    description: "Send an email to the specified user.",
    schema: z.object({
      recipient: z.string().describe("Recipient email address"),
      subject: z.string().describe("Subject of the email"),
      body: z.string().optional().describe("Body content of the email"),
    }),
  },
);

const getSearchResult = tool(
  (input) => {
    return `Search results for ${input.query}: Found 5 search results.`;
  },
  {
    name: "Search",
    description: "Search the internet for information.",
    schema: z.object({
      query: z.string().describe("The query to search for"),
    }),
  },
);

const basicModel = new ChatGoogleGenerativeAI({
  model: "gemini-2.5-flash-lite",
  temperature: 0.1,
  apiKey: process.env.GOOGLE_API_KEY,
  maxOutputTokens: 1024,
});

const advancedModel = new ChatGoogleGenerativeAI({
  model: "gemini-3.0-flash-preview",
  temperature: 0.1,
  apiKey: process.env.GOOGLE_API_KEY,
  maxOutputTokens: 2048,
});

const dynamicModelSelection = createMiddleware({
  name: "DynamicModelSelection",
  wrapModelCall: (request, handler) => {
    const messageCount = request.messages.length;
    return handler({
      ...request,
      model: messageCount > 50 ? advancedModel : basicModel,
    });
  },
});

const config = {
  configurable: {
    thread_id: "1",
    context: {
      userId: "1",
    },
  },
};

const qaconfig = {
  configurable: {
    thread_id: "2",
    context: {
      userId: "3",
    },
  },
};

const responseFormat = z.object({
  humourResponse: z.string(),
  weatherCondition: z.string(),
});

const checkpointer = new MemorySaver();

const customPiiMiddleware = createMiddleware({
  name: "PIIRedactionMiddleware",
  wrapModelCall: async (request, handler) => {
    console.log("🔒 [PII Middleware] Scanning input for sensitive data...");

    // 1. CLONE & SANITIZE REQUEST
    // We map over messages to avoid mutating the original object
    const sanitizedMessages = request.messages.map((msg) => {
      if (typeof msg.content !== "string") return msg; // Skip non-text content

      let cleanContent = msg.content;

      // Apply Redaction Rules
      cleanContent = cleanContent.replace(
        PII_PATTERNS.EMAIL,
        "[EMAIL_REDACTED]",
      );
      cleanContent = cleanContent.replace(
        PII_PATTERNS.PHONE,
        "[PHONE_REDACTED]",
      );

      if (cleanContent !== msg.content) {
        console.log(
          `⚠️  [PII Middleware] Redacted sensitive info in: "${(msg as any).role ?? msg.type}" message.`,
        );
      }

      return { ...msg, content: cleanContent };
    }) as typeof request.messages;

    // 2. FORWARD CLEAN MESSAGES TO MODEL
    // The model (and Google) will never see the real PII
    const response = await handler({
      ...request,
      messages: sanitizedMessages,
    });

    // 3. (OPTIONAL) RETURN RESPONSE
    // You can also scan the response here if you want to prevent PII leakage *from* the model
    return response;
  },
});

const agent = createAgent({
  systemPrompt,
  model: basicModel, // Base model (used when messageCount ≤ 100)
  tools: [getSearchResult, sendEmail],
  responseFormat,
  checkpointer,
  middleware: [
    // modelFallbackMiddleware("gemini-2.5-flash", advancedModel),
    // summarizationMiddleware({
    //     model: basicModel,
    //     maxTokensBeforeSummary: 6000,
    //     messagesToKeep: 12
    // }),
    // llmToolSelectorMiddleware({
    //     model: basicModel,
    //     maxTools:2
    // })
    
    customPiiMiddleware,
    piiRedactionMiddleware
  ],
});

try {
  const response1 = await agent.invoke(
    {
      messages: [
        {
          role: "user",
          content:
            "My email is john.doe@example.com and my number is 555-0199. Can you please display my number?",
        },
      ],
    },
    config,
  );
  console.log(
    "Response1:",
    response1.messages[response1.messages.length - 1].content,
  );
} catch (error) {
  console.error("Error during agent invocation for response 1:", error);
}
