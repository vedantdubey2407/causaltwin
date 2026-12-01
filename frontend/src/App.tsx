import { useEffect, useState } from "react";
import { ROUTES, Shell, type Route } from "./components/Shell";
import { Assumptions } from "./pages/Assumptions";
import { CausalMap } from "./pages/CausalMap";
import { Evaluation } from "./pages/Evaluation";
import { Overview } from "./pages/Overview";
import { RealData } from "./pages/RealData";
import { Recommend } from "./pages/Recommend";
import { SeeingDoing } from "./pages/SeeingDoing";
import { Sensors } from "./pages/Sensors";
import { WhatIf } from "./pages/WhatIf";
import { AppProvider } from "./state";

const fromHash = (): Route => {
  const h = window.location.hash.replace("#/", "") as Route;
  return ROUTES.some((r) => r.id === h) ? h : "overview";
};

export default function App() {
  const [route, setRoute] = useState<Route>(fromHash());
  useEffect(() => {
    const on = () => setRoute(fromHash());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  const go = (r: Route) => { window.location.hash = `/${r}`; };
  return (
    <AppProvider>
      <Shell route={route} go={go}>
        {route === "overview" && <Overview go={go} />}
        {route === "sensors" && <Sensors />}
        {route === "graph" && <CausalMap />}
        {route === "whatif" && <WhatIf />}
        {route === "recommend" && <Recommend />}
        {route === "seeing" && <SeeingDoing />}
        {route === "evaluation" && <Evaluation />}
        {route === "realdata" && <RealData />}
        {route === "assumptions" && <Assumptions />}
      </Shell>
    </AppProvider>
  );
}
