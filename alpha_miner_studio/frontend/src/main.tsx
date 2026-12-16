import React from "react";
import ReactDOM from "react-dom/client";
import { ConfigProvider, theme } from "antd";
import zhCN from "antd/locale/zh_CN";
import "./index.css";
import App from "./App";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <ConfigProvider
      locale={zhCN}
      theme={{
        algorithm: [theme.darkAlgorithm, theme.compactAlgorithm],
        token: {
          colorPrimary: "#00c896",
          colorBgBase: "#0a0e17",
          colorBgContainer: "#111827",
          colorBgElevated: "#161f30",
          colorBorder: "#1e293b",
          borderRadius: 6,
          fontFamily: "'Inter', -apple-system, BlinkMacSystemFont, 'SF Mono', Menlo, monospace",
        },
      }}
    >
      <App />
    </ConfigProvider>
  </React.StrictMode>
);
