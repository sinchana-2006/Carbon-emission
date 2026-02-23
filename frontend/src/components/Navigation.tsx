import { Link } from "react-router-dom";

export default function Navigation(){
  return (
    <nav className="bg-white shadow-sm">
      <div className="container mx-auto px-4 py-3 flex justify-between items-center">
        <Link to="/" className="font-bold text-lg">EcoForecast</Link>
        <div className="flex gap-4">
          <Link to="/individual" className="text-sm">Individual</Link>
          <Link to="/industry" className="text-sm">Industry</Link>
        </div>
      </div>
    </nav>
  );
}
