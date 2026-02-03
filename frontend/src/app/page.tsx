"use client";
import { useState, useRef, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";
import axios from "axios";
import { Upload, ArrowRight, Activity, Trophy, GraduationCap, Eye, Lightbulb, Share2, Send } from "lucide-react";

export default function Home() {
  const [view, setView] = useState("landing");

  if (view === "landing") {
    return (
      <div className="min-h-screen flex flex-col items-center justify-center relative overflow-hidden bg-white">
        {/* Animated Blobs */}
        <div className="absolute top-[-10%] left-[-10%] w-96 h-96 bg-blue-100 rounded-full mix-blend-multiply filter blur-3xl opacity-40 animate-blob"></div>
        <div className="absolute top-[-10%] right-[-10%] w-96 h-96 bg-purple-100 rounded-full mix-blend-multiply filter blur-3xl opacity-40 animate-blob animation-delay-2000"></div>
        
        <div className="z-10 text-center max-w-4xl px-6">
          <motion.h1 
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="text-7xl font-bold tracking-tighter mb-6 text-black"
          >
            Universal AI.
          </motion.h1>
          <motion.p 
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 0.2 }}
            className="text-2xl text-gray-400 mb-12 font-light"
          >
            Six Engines. One Interface. Infinite Intelligence.
          </motion.p>

          <motion.button
            whileHover={{ scale: 1.05 }}
            whileTap={{ scale: 0.95 }}
            onClick={() => setView("app")}
            className="px-10 py-4 bg-black text-white rounded-full text-lg font-medium shadow-2xl flex items-center gap-3 mx-auto"
          >
            Initialize Platform <ArrowRight className="w-5 h-5" />
          </motion.button>
        </div>
      </div>
    );
  }

  return <AppInterface />;
}

function AppInterface() {
  // --- STATE ---
  const [activeModel, setActiveModel] = useState("F1 Performance");
  const [inputText, setInputText] = useState("");
  const [chatHistory, setChatHistory] = useState<{role: string, content: string}[]>([]);
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // --- MODEL CONFIGURATION ---
  const models = [
    { id: "F1 Performance", icon: Activity, color: "bg-red-500", desc: "Race Prediction (XGBoost)" },
    { id: "Sports Betting", icon: Trophy, color: "bg-green-500", desc: "Match Odds (XGBoost)" },
    { id: "Student Success", icon: GraduationCap, color: "bg-blue-500", desc: "Retention (LSTM)" },
    { id: "Vision (YOLO)", icon: Eye, color: "bg-purple-500", desc: "Object Detection (CNN)" },
    { id: "Idea Validator", icon: Lightbulb, color: "bg-yellow-500", desc: "Viral Meter (NLP)" },
    { id: "Graph Network", icon: Share2, color: "bg-pink-500", desc: "Relationship (GNN)" },
  ];

  // --- HELPER: GET CURRENT ICON ---
  // This lines fixes the error by finding the icon object for the active model string
  const activeModelData = models.find(m => m.id === activeModel) || models[0];
  const ActiveIcon = activeModelData.icon; 

  // Auto-scroll to bottom of chat
  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [chatHistory, loading]);

  // --- HANDLERS ---
  const handleGenerate = async () => {
    if (!inputText && !imageFile) return;

    setLoading(true);
    const newHistory = [...chatHistory, { role: "user", content: inputText || "[Image Uploaded]" }];
    setChatHistory(newHistory);

    const formData = new FormData();
    formData.append("message", inputText);
    formData.append("selected_model", activeModel);
    if (imageFile) formData.append("file", imageFile);

    try {
      // Direct call to backend
      const res = await axios.post("http://localhost:8000/chat-multimodal", formData);
      setChatHistory([...newHistory, { role: "ai", content: res.data.reply }]);
    } catch (err) {
      setChatHistory([...newHistory, { role: "ai", content: "⚠️ System Offline: Is the backend running?" }]);
    }
    
    setInputText("");
    setImageFile(null);
    setLoading(false);
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleGenerate();
    }
  };

  return (
    <div className="flex h-screen bg-[#F3F4F6] font-sans text-gray-900 overflow-hidden">
      
      {/* LEFT SIDEBAR - MODEL SELECTOR */}
      <div className="w-80 bg-white border-r border-gray-200 flex flex-col p-6 shadow-sm z-20">
        <h2 className="text-xs font-bold tracking-widest text-gray-400 mb-6 uppercase">Active Neural Engine</h2>
        
        <div className="space-y-3 flex-1 overflow-y-auto">
          {models.map((m) => {
            const isActive = activeModel === m.id;
            return (
              <button
                key={m.id}
                onClick={() => setActiveModel(m.id)}
                className={`w-full flex items-center gap-4 p-4 rounded-xl transition-all duration-200 text-left border ${
                  isActive 
                    ? "bg-gray-50 border-black shadow-md scale-[1.02]" 
                    : "bg-white border-transparent hover:bg-gray-50 hover:border-gray-200"
                }`}
              >
                <div className={`w-10 h-10 rounded-full flex items-center justify-center text-white shadow-sm ${m.color}`}>
                  <m.icon className="w-5 h-5" />
                </div>
                <div>
                  <div className={`font-semibold text-sm ${isActive ? "text-black" : "text-gray-600"}`}>
                    {m.id}
                  </div>
                  <div className="text-[10px] text-gray-400 font-medium tracking-wide">
                    {m.desc}
                  </div>
                </div>
              </button>
            );
          })}
        </div>

        <div className="pt-6 border-t border-gray-100">
          <div className="flex items-center gap-3">
            <div className="w-2 h-2 rounded-full bg-green-500 animate-pulse"></div>
            <span className="text-xs font-medium text-gray-500">System Online</span>
          </div>
        </div>
      </div>

      {/* MAIN CHAT AREA */}
      <div className="flex-1 flex flex-col relative">
        
        {/* Chat Feed */}
        <div className="flex-1 overflow-y-auto p-8 space-y-6" ref={scrollRef}>
          <AnimatePresence>
            {chatHistory.length === 0 && (
              <motion.div 
                initial={{ opacity: 0 }} 
                animate={{ opacity: 1 }}
                className="h-full flex flex-col items-center justify-center text-gray-300 opacity-50"
              >
                {/* FIXED LINE BELOW: Using the ActiveIcon variable we defined */}
                <ActiveIcon className="w-24 h-24 mb-4" />
                <p>Select a model and start typing...</p>
              </motion.div>
            )}
            
            {chatHistory.map((msg, i) => (
              <motion.div
                key={i}
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}
              >
                <div 
                  className={`max-w-[70%] p-5 rounded-2xl text-sm leading-relaxed shadow-sm ${
                    msg.role === "user" 
                      ? "bg-black text-white rounded-br-none" 
                      : "bg-white text-gray-700 border border-gray-100 rounded-bl-none"
                  }`}
                >
                  <div dangerouslySetInnerHTML={{ __html: msg.content.replace(/\n/g, "<br/>").replace(/\*\*(.*?)\*\*/g, "<b>$1</b>") }} />
                </div>
              </motion.div>
            ))}

            {loading && (
              <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="flex justify-start">
                <div className="bg-white px-6 py-4 rounded-full shadow-sm border border-gray-100 flex gap-2 items-center">
                  <div className="w-2 h-2 bg-gray-400 rounded-full animate-bounce"></div>
                  <div className="w-2 h-2 bg-gray-400 rounded-full animate-bounce delay-100"></div>
                  <div className="w-2 h-2 bg-gray-400 rounded-full animate-bounce delay-200"></div>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        {/* Input Area */}
        <div className="p-6 bg-white/80 backdrop-blur-md border-t border-gray-200">
          <div className="max-w-4xl mx-auto relative flex items-end gap-4 p-2 bg-gray-50 rounded-3xl border border-gray-200 shadow-inner focus-within:border-gray-400 focus-within:ring-4 focus-within:ring-gray-100 transition-all">
            
            {/* Upload Button */}
            <button 
              onClick={() => fileInputRef.current?.click()}
              className="p-3 text-gray-400 hover:text-black hover:bg-gray-200 rounded-full transition-colors relative"
            >
              <Upload className="w-5 h-5" />
              {imageFile && (
                <span className="absolute top-2 right-2 w-2 h-2 bg-red-500 rounded-full border border-white"></span>
              )}
            </button>
            <input 
              type="file" 
              ref={fileInputRef} 
              className="hidden" 
              accept="image/*"
              onChange={(e) => e.target.files?.[0] && setImageFile(e.target.files[0])}
            />

            {/* Text Area */}
            <textarea
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={`Ask ${activeModel}...`}
              className="flex-1 bg-transparent border-none outline-none text-gray-800 text-sm py-3 resize-none max-h-32 min-h-[44px]"
              rows={1}
            />

            {/* Send Button */}
            <button 
              onClick={handleGenerate}
              disabled={loading || (!inputText && !imageFile)}
              className="p-3 bg-black text-white rounded-full hover:scale-105 disabled:opacity-50 disabled:hover:scale-100 transition-all shadow-lg"
            >
              <Send className="w-4 h-4" />
            </button>
          </div>
          <div className="text-center mt-3">
            <span className="text-[10px] text-gray-400 uppercase tracking-widest">
              Running on Localhost • Python Backend Active
            </span>
          </div>
        </div>

      </div>
    </div>
  );
}