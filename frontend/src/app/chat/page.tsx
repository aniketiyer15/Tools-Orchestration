"use client";

import React from "react";
import ChatWindow from "@/components/chat/ChatWindow";

export default function ChatPage() {
  return (
    <div className="h-[calc(100vh-3rem)] -m-6 flex flex-col">
      <ChatWindow />
    </div>
  );
}
